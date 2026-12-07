package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// rejectedResult is what the model is told about a call the user rejected
// without a reason, as laravel/ai tells it.
const rejectedResult = "The user rejected this tool call."

// ErrNothingPending is returned by [Resume] when the conversation has no tool
// call waiting for approval.
var ErrNothingPending = errors.New("ai: there are no tool calls pending approval")

// PendingApproval is a tool call that waits for a person to approve it.
type PendingApproval struct {
	// ID is the tool call's id, which [Decisions] are keyed by.
	ID        string
	Tool      string
	Arguments json.RawMessage
	// Reason is why the tool asks for approval, or "".
	Reason string
}

// Approvable is a tool that may ask for approval before it runs. Wrap a tool
// with [RequireApproval] or [RequireApprovalIf] rather than implementing it.
type Approvable interface {
	Tool
	// NeedsApproval reports whether the call with arguments must wait for
	// approval, and why.
	NeedsApproval(ctx context.Context, arguments json.RawMessage) (reason string, needed bool)
}

type approvalTool struct {
	Tool
	needs func(ctx context.Context, arguments json.RawMessage) (string, bool)
}

func (t approvalTool) NeedsApproval(ctx context.Context, arguments json.RawMessage) (string, bool) {
	return t.needs(ctx, arguments)
}

// RequireApproval returns tool changed to pause the run before every call
// until a person approves it with [Resume], such as a tool that refunds
// money. reason, which may be "", tells the person why:
//
//	ai.RequireApproval(tools.Refund(), "Refunds move real money.")
func RequireApproval(tool Tool, reason string) Tool {
	return approvalTool{Tool: tool, needs: func(context.Context, json.RawMessage) (string, bool) { return reason, true }}
}

// RequireApprovalIf returns tool changed to pause the run before the calls
// for which needs returns true, such as refunds over $100. needs receives
// the call's arguments decoded into the tool's input type; arguments that
// don't decode always need approval.
func RequireApprovalIf[In any](tool Tool, needs func(ctx context.Context, in In) (reason string, needed bool)) Tool {
	return approvalTool{Tool: tool, needs: func(ctx context.Context, arguments json.RawMessage) (string, bool) {
		var in In
		if err := json.Unmarshal(arguments, &in); err != nil {
			return "", true
		}

		return needs(ctx, in)
	}}
}

// approvalFor returns the pending approval a call needs, or nil.
func approvalFor(ctx context.Context, tools []Tool, call ToolCall) *PendingApproval {
	for _, tool := range tools {
		approvable, ok := tool.(Approvable)
		if !ok || tool.Name() != call.Name {
			continue
		}
		reason, needed := approvable.NeedsApproval(ctx, call.Arguments)
		if !needed {
			return nil
		}

		return &PendingApproval{ID: call.ID, Tool: call.Name, Arguments: call.Arguments, Reason: reason}
	}

	return nil
}

// Decision is what a person decided about a pending tool call.
type Decision struct {
	action    string
	result    string
	arguments json.RawMessage
}

// Approve lets the tool call run.
func Approve() Decision { return Decision{action: "approve"} }

// Reject stops the tool call. With a reason, the model reads it and the run
// continues; with "", the turn ends without asking the model again.
func Reject(reason string) Decision { return Decision{action: "reject", result: reason} }

// Edit lets the tool call run with arguments instead of the model's, such
// as a smaller refund. arguments is encoded as JSON.
func Edit(arguments any) Decision {
	encoded, err := json.Marshal(arguments)
	if err != nil {
		return Decision{action: "edit", result: err.Error()}
	}

	return Decision{action: "edit", arguments: encoded}
}

// Decisions are decisions keyed by tool call id. The key "*" decides every
// pending call without its own decision.
type Decisions map[string]Decision

// ApproveAll approves every pending tool call.
func ApproveAll() Decisions { return Decisions{"*": Approve()} }

// RejectAll rejects every pending tool call; see [Reject].
func RejectAll(reason string) Decisions { return Decisions{"*": Reject(reason)} }

// ApprovalMismatchError is returned by [Resume] when the decisions don't
// match the pending tool calls: they name a call that isn't pending, or miss
// one without a "*" decision.
type ApprovalMismatchError struct {
	// Pending are the tool calls that wait for a decision.
	Pending []PendingApproval
}

func (e *ApprovalMismatchError) Error() string {
	ids := make([]string, 0, len(e.Pending))
	for _, p := range e.Pending {
		ids = append(ids, p.ID)
	}

	return "ai: the approval decisions don't match the pending tool calls: " + strings.Join(ids, ", ")
}

// validate checks decisions against the pending calls.
func (d Decisions) validate(pending []PendingApproval) error {
	ids := map[string]bool{}
	for _, p := range pending {
		ids[p.ID] = true
		if _, ok := d[p.ID]; !ok && d["*"].action == "" {
			return &ApprovalMismatchError{Pending: pending}
		}
	}
	for id, decision := range d {
		if id == "*" && decision.action == "edit" {
			return errors.New("ai: the \"*\" decision can't edit arguments")
		}
		if decision.action == "edit" && decision.arguments == nil {
			return fmt.Errorf("ai: the edited arguments for %s can't be encoded: %s", id, decision.result)
		}
		if id != "*" && !ids[id] {
			return &ApprovalMismatchError{Pending: pending}
		}
	}

	return nil
}

// decide runs or rejects each pending call. It reports whether the model
// should be asked again: not when a call was rejected without a reason.
func (d Decisions) decide(ctx context.Context, tools []Tool, pending []PendingApproval) ([]ToolResult, bool) {
	results := make([]ToolResult, 0, len(pending))
	proceed := true
	for _, p := range pending {
		decision, ok := d[p.ID]
		if !ok {
			decision = d["*"]
		}
		if decision.action == "reject" {
			result := decision.result
			if result == "" {
				result, proceed = rejectedResult, false
			}
			results = append(results, ToolResult{ID: p.ID, Name: p.Tool, Result: result, Denied: true})

			continue
		}
		arguments := p.Arguments
		if decision.action == "edit" {
			arguments = decision.arguments
		}
		results = append(results, runTool(ctx, tools, ToolCall{ID: p.ID, Name: p.Tool, Arguments: arguments}))
	}

	return results, proceed
}
