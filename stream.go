package ai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"iter"
	"net/http"

	"go.laravel.com/httpclient"
	"go.laravel.com/web"
)

// Stream event types, as laravel/ai names them.
const (
	EventStreamStart = "stream_start"
	EventTextDelta   = "text_delta"
	EventToolCall    = "tool_call"
	EventToolResult  = "tool_result"
	EventStreamEnd   = "stream_end"
)

// errorBodyLimit is how much of a failed stream's body is read for its
// error message.
const errorBodyLimit = 8 << 10

// sseEventName is the SSE event name [StreamResponse] sends, the one an
// EventSource's onmessage receives.
const sseEventName = "message"

// errStopped ends a stream whose caller stopped iterating.
var errStopped = errors.New("ai: stream stopped")

// StreamEvent is one event of a streamed prompt. Type says which fields are
// set:
//
//   - stream_start: Provider and Model.
//   - text_delta: Delta, the next piece of text.
//   - tool_call: ToolCall, before the tool runs.
//   - tool_result: ToolResult, after it ran.
//   - stream_end: Reason, Usage, and the whole Response.
type StreamEvent struct {
	Type       string
	Provider   string
	Model      string
	Delta      string
	ToolCall   *ToolCall
	ToolResult *ToolResult
	Reason     string
	Usage      *Usage
	Response   *Response
}

// MarshalJSON encodes the event the way laravel/ai sends it to browsers.
func (e StreamEvent) MarshalJSON() ([]byte, error) {
	out := map[string]any{"type": e.Type}
	switch e.Type {
	case EventStreamStart:
		out["provider"], out["model"] = e.Provider, e.Model
	case EventTextDelta:
		out["delta"] = e.Delta
	case EventToolCall:
		if e.ToolCall != nil {
			out["tool_id"], out["tool_name"], out["arguments"] = e.ToolCall.ID, e.ToolCall.Name, objectOrEmpty(e.ToolCall.Arguments)
		}
	case EventToolResult:
		if e.ToolResult != nil {
			out["tool_id"], out["tool_name"], out["result"] = e.ToolResult.ID, e.ToolResult.Name, e.ToolResult.Result
			out["successful"] = !e.ToolResult.Failed
		}
	case EventStreamEnd:
		out["reason"], out["usage"] = e.Reason, e.Usage
	}

	return json.Marshal(out)
}

// Stream prompts agent and yields its answer as it arrives, the counterpart
// of laravel/ai's $agent->stream(). The last event, stream_end, carries the
// whole [Response]. A provider that fails before the first event fails over
// like [Prompt] does.
//
//	for event, err := range ai.Stream(ctx, SalesCoach{}, "Analyze this transcript...") {
//		if err != nil {
//			return err
//		}
//		fmt.Print(event.Delta)
//	}
func Stream(ctx context.Context, agent Agent, prompt string, opts ...Option) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		send := func(event StreamEvent) error {
			if !yield(event, nil) {
				return errStopped
			}

			return nil
		}
		if _, err := run(ctx, agent, prompt, nil, opts, send); err != nil && !errors.Is(err, errStopped) {
			yield(StreamEvent{}, err)
		}
	}
}

// StreamResponse streams agent's answer to the browser as server-sent
// events, each a JSON [StreamEvent], ending with "[DONE]", as laravel/ai
// does when a route returns $agent->stream():
//
//	route.Post("/chat", func(r *web.Request) *web.Response {
//		return ai.StreamResponse(r, SalesCoach{}, r.FormValue("prompt"))
//	})
func StreamResponse(ctx context.Context, agent Agent, prompt string, opts ...Option) *web.Response {
	return web.EventStream{
		Stream: func(send func(web.Event) error) error {
			for event, err := range Stream(ctx, agent, prompt, opts...) {
				if err != nil {
					return err
				}
				data, err := json.Marshal(event)
				if err != nil {
					return err
				}
				if err := send(web.Event{Name: sseEventName, Data: string(data)}); err != nil {
					return err
				}
			}

			return nil
		},
		End: &web.Event{Name: sseEventName, Data: "[DONE]"},
	}.Response()
}

// emitter sends one attempt's stream events, starting with stream_start
// before the first of them. A nil send means the prompt isn't streamed.
type emitter struct {
	send            func(StreamEvent) error
	provider, model string
	started         bool
}

func (e *emitter) streaming() bool { return e != nil && e.send != nil }

func (e *emitter) emit(event StreamEvent) error {
	if !e.streaming() {
		return nil
	}
	if !e.started {
		e.started = true
		if err := e.send(StreamEvent{Type: EventStreamStart, Provider: e.provider, Model: e.model}); err != nil {
			return err
		}
	}

	return e.send(event)
}

func (e *emitter) delta(text string) error {
	if text == "" {
		return nil
	}

	return e.emit(StreamEvent{Type: EventTextDelta, Delta: text})
}

// finish sends stream_end for response.
func (e *emitter) finish(response *Response) error {
	reason := ""
	if len(response.Steps) > 0 {
		reason = response.Steps[len(response.Steps)-1].FinishReason
	}
	usage := response.Usage

	return e.emit(StreamEvent{Type: EventStreamEnd, Reason: reason, Usage: &usage, Response: response})
}

// openStream sends a streaming request and returns its body, or a
// [ProviderError] when the provider can't be reached or answers with an
// error status.
func openStream(ctx context.Context, provider string, client *httpclient.Client, url string) (io.ReadCloser, error) {
	res, err := client.Stream(ctx, http.MethodPost, url)
	if err != nil {
		return nil, &ProviderError{Provider: provider, kind: ErrProviderOverloaded, cause: err}
	}
	if res.StatusCode < http.StatusOK || res.StatusCode >= http.StatusMultipleChoices {
		defer res.Body.Close()
		body, _ := io.ReadAll(io.LimitReader(res.Body, errorBodyLimit))

		return nil, statusError(provider, res.StatusCode, body, nil)
	}

	return res.Body, nil
}

// readEvents decodes each server-sent event of body as T and hands it to
// handle, until handle returns done or an error. A "[DONE]" event ends the
// stream.
func readEvents[T any](body io.Reader, handle func(T) (done bool, err error)) error {
	for event, err := range httpclient.Events(body) {
		if err != nil {
			return err
		}
		if event.Data == "[DONE]" {
			return nil
		}
		var decoded T
		if err := json.Unmarshal([]byte(event.Data), &decoded); err != nil {
			return err
		}
		done, err := handle(decoded)
		if err != nil || done {
			return err
		}
	}

	return nil
}
