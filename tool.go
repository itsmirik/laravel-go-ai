package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"go.laravel.com/validation"
)

// Tool is something an agent may do, such as looking up an order. Create one
// with [NewTool].
type Tool interface {
	// Name is what the model calls the tool by.
	Name() string
	// Description tells the model what the tool does.
	Description() string
	// Schema describes the tool's arguments.
	Schema() *jsonschema.Schema
	// Call runs the tool with the model's arguments.
	Call(ctx context.Context, arguments json.RawMessage) (string, error)
}

// invalidArguments is returned by a tool whose arguments failed its schema or
// validation rules. Its message goes back to the model so it can correct the
// call.
type invalidArguments struct{ message string }

func (e *invalidArguments) Error() string { return e.message }

// typedTool is a [Tool] whose arguments decode into In.
type typedTool[In any] struct {
	name, description string
	schema            *jsonschema.Schema
	resolved          *jsonschema.Resolved
	handle            func(ctx context.Context, in In) (string, error)
}

// NewTool returns a tool that runs handle with the model's arguments decoded
// into In, a struct whose fields are the tool's parameters, the counterpart
// of a laravel/ai Tool class.
//
// The schema is inferred from In: each field's json tag names a parameter,
// fields without omitempty are required, and a jsonschema tag describes the
// parameter to the model. Arguments that fail the schema, or the Rules method
// of *In when it has one, never reach handle: the model receives the reasons
// and may call the tool again. When handle returns an error, the model
// receives "The tool call failed: " and the error's message.
//
//	type ForecastInput struct {
//		City string `json:"city" jsonschema:"The city to forecast"`
//	}
//
//	ai.NewTool("forecast", "Get the weather forecast for a city.", weather.Forecast)
//
// NewTool panics if In isn't a struct.
func NewTool[In any](name, description string, handle func(ctx context.Context, in In) (string, error)) Tool {
	if t := reflect.TypeFor[In](); t.Kind() != reflect.Struct {
		panic(fmt.Sprintf("ai: tool %q input must be a struct, not %s", name, t))
	}
	schema, err := jsonschema.For[In](nil)
	if err != nil {
		panic(fmt.Sprintf("ai: tool %q can't infer an input schema: %v", name, err))
	}
	resolved, err := schema.Resolve(nil)
	if err != nil {
		panic(fmt.Sprintf("ai: tool %q has an invalid input schema: %v", name, err))
	}

	return &typedTool[In]{name: name, description: description, schema: schema, resolved: resolved, handle: handle}
}

func (t *typedTool[In]) Name() string               { return t.name }
func (t *typedTool[In]) Description() string        { return t.description }
func (t *typedTool[In]) Schema() *jsonschema.Schema { return t.schema }

func (t *typedTool[In]) Call(ctx context.Context, arguments json.RawMessage) (string, error) {
	var in In
	if len(arguments) == 0 || string(arguments) == "null" {
		arguments = json.RawMessage("{}")
	}
	var instance map[string]any
	if err := json.Unmarshal(arguments, &instance); err != nil {
		return "", &invalidArguments{"The arguments must be a JSON object."}
	}
	if err := t.resolved.Validate(instance); err != nil {
		return "", &invalidArguments{"The arguments are invalid: " + err.Error()}
	}
	if err := json.Unmarshal(arguments, &in); err != nil {
		return "", &invalidArguments{"The arguments are invalid: " + err.Error()}
	}
	failures, err := validation.Validate(ctx, &in)
	if err != nil {
		return "", err
	}
	if len(failures) > 0 {
		return "", &invalidArguments{validationMessage(failures)}
	}

	return t.handle(ctx, in)
}

func validationMessage(failures validation.Errors) string {
	var b strings.Builder
	b.WriteString("The arguments are invalid:")
	for field, messages := range failures.All() {
		for _, message := range messages {
			fmt.Fprintf(&b, "\n- %s: %s", field, message)
		}
	}

	return b.String()
}

// runTool calls the tool call names among tools and returns its result,
// turning failures into results the model can read.
func runTool(ctx context.Context, tools []Tool, call ToolCall) (result ToolResult) {
	result = ToolResult{ID: call.ID, Name: call.Name}
	var tool Tool
	for _, t := range tools {
		if t.Name() == call.Name {
			tool = t
		}
	}
	if tool == nil {
		names := make([]string, 0, len(tools))
		for _, t := range tools {
			names = append(names, t.Name())
		}
		result.Result = fmt.Sprintf("There is no tool named %q. The available tools are: %s.", call.Name, strings.Join(names, ", "))
		result.Failed = true

		return result
	}
	defer func() {
		if p := recover(); p != nil {
			result.Result, result.Failed = fmt.Sprintf("The tool call failed: %v", p), true
		}
	}()
	output, err := tool.Call(ctx, call.Arguments)
	if invalid := (*invalidArguments)(nil); errors.As(err, &invalid) {
		result.Result, result.Failed = invalid.message, true

		return result
	}
	if err != nil {
		result.Result, result.Failed = "The tool call failed: "+err.Error(), true

		return result
	}
	result.Result = output

	return result
}
