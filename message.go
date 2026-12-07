package ai

import (
	"encoding/json"

	"go.laravel.com/httpclient"
)

// Role is who wrote a message.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	// RoleTool is a message that carries tool results back to the model.
	RoleTool Role = "tool_result"
)

// Message is one message of a conversation.
type Message struct {
	Role    Role
	Content string
	// ToolCalls are the tools an assistant message called.
	ToolCalls []ToolCall
	// ToolResults are the results a tool message carries.
	ToolResults []ToolResult
	// replay holds a provider's own record of an assistant turn, such as
	// Gemini's thought steps, which it needs back verbatim.
	replay []json.RawMessage
}

// UserMessage returns a message from the user.
func UserMessage(content string) Message { return Message{Role: RoleUser, Content: content} }

// AssistantMessage returns a message from the model.
func AssistantMessage(content string) Message {
	return Message{Role: RoleAssistant, Content: content}
}

// ToolCall is a model's request to call a tool.
type ToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// ToolResult is what a tool returned to the model.
type ToolResult struct {
	ID     string
	Name   string
	Result string
	// Failed reports that the tool returned an error, or that its arguments
	// were invalid or the tool doesn't exist.
	Failed bool
	// Denied reports that a person rejected the call; see [Reject].
	Denied bool
}

// Usage counts the tokens of one or more requests.
type Usage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	// CacheReadTokens and CacheWriteTokens count prompt-cache tokens, when
	// the provider reports them.
	CacheReadTokens  int `json:"cache_read_input_tokens"`
	CacheWriteTokens int `json:"cache_write_input_tokens"`
}

func (u Usage) add(other Usage) Usage {
	return Usage{
		InputTokens:      u.InputTokens + other.InputTokens,
		OutputTokens:     u.OutputTokens + other.OutputTokens,
		CacheReadTokens:  u.CacheReadTokens + other.CacheReadTokens,
		CacheWriteTokens: u.CacheWriteTokens + other.CacheWriteTokens,
	}
}

// Step is one request of a prompt and what came back.
type Step struct {
	Text         string
	ToolCalls    []ToolCall
	ToolResults  []ToolResult
	Usage        Usage
	FinishReason string
	// Raw is the provider's HTTP response, for headers such as rate limits.
	Raw *httpclient.Response
	// replay is the provider's own record of the step, sent back with the
	// next request.
	replay []json.RawMessage
}

// Response is an agent's answer to a prompt.
type Response struct {
	// Text is the final step's text.
	Text string
	// Steps are every request the prompt made, in order.
	Steps []Step
	// Usage sums every step's tokens.
	Usage Usage
	// Provider and Model answered the final step.
	Provider string
	Model    string
	// Raw is the final step's HTTP response.
	Raw *httpclient.Response
	// ConversationID is the stored conversation the prompt belongs to, when
	// it was prompted with [ForUser], [Continue], or a related option.
	ConversationID string
	// PendingApprovals are tool calls that paused the run until a person
	// approves or rejects them with [Resume].
	PendingApprovals []PendingApproval
}

// String returns the response's text.
func (r *Response) String() string { return r.Text }

// ToolCalls returns every tool call of every step.
func (r *Response) ToolCalls() []ToolCall {
	var calls []ToolCall
	for _, step := range r.Steps {
		calls = append(calls, step.ToolCalls...)
	}

	return calls
}

// ToolResults returns every tool result of every step.
func (r *Response) ToolResults() []ToolResult {
	var results []ToolResult
	for _, step := range r.Steps {
		results = append(results, step.ToolResults...)
	}

	return results
}
