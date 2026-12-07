package ai

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"time"

	"go.laravel.com/db"
)

// errResumeNeedsConversation is returned when Resume isn't given the
// conversation the run paused in.
var errResumeNeedsConversation = errors.New("ai: Resume needs the paused conversation: pass ai.Continue(id, user)")

// Resume continues a run that paused for approval, applying decisions to
// its pending tool calls, as laravel/ai resumes a prompt given decisions.
// Pass the conversation the run paused in:
//
//	response, err := ai.Resume(ctx, agents.Support{}, ai.Decisions{"toolu_1": ai.Approve()}, ai.Continue(id, user))
//
// Approved and edited calls run; rejected ones tell the model why. A
// rejection without a reason ends the turn without asking the model again,
// returning an empty response. The decisions must match the pending calls,
// or Resume returns an [*ApprovalMismatchError] listing them.
func Resume(ctx context.Context, agent Agent, decisions Decisions, opts ...Option) (*Response, error) {
	options := resolveOptions(agent, opts)
	if options.conversation == nil || options.conversation.id == "" && !options.conversation.last {
		return nil, errResumeNeedsConversation
	}
	open, _, err := openConversation(ctx, agent, options)
	if err != nil {
		return nil, err
	}
	if open.isNew {
		return nil, ErrNothingPending
	}
	store := conversationStore{}
	paused, err := store.pausedTurn(ctx, open.id)
	if err != nil {
		return nil, err
	}
	pending := paused.pending()
	if len(pending) == 0 {
		return nil, ErrNothingPending
	}
	if err := decisions.validate(pending); err != nil {
		return nil, err
	}
	results, proceed := decisions.decide(ctx, toolsFor(agent, options), pending)
	paused = paused.withResults(results)
	if !proceed {
		if err := store.updatePaused(ctx, open.id, paused, nil, statusCompleted); err != nil {
			return nil, err
		}

		return &Response{ConversationID: open.id}, nil
	}
	// The results are stored before the model is asked again, so a failed
	// continuation doesn't run approved tools twice.
	if err := store.updatePaused(ctx, open.id, paused, nil, statusPaused); err != nil {
		return nil, err
	}
	messages := func() ([]Message, error) { return store.latestMessages(ctx, open.id, maxConversationMessages) }
	response, _, err := generate(ctx, agent, "", nil, options, messages, nil)
	if err != nil {
		return nil, err
	}
	if err := store.updatePaused(ctx, open.id, paused, response, statusFor(response)); err != nil {
		return nil, err
	}
	resumed := *response
	resumed.ConversationID = open.id

	return &resumed, nil
}

// pausedRow is the stored assistant message of a run that waits for
// approval.
type pausedRow struct {
	ID      string
	Content string
	Steps   []storedStep
	Usage   Usage
}

// pending returns the calls that wait for a decision.
func (p pausedRow) pending() []PendingApproval {
	var pending []PendingApproval
	for _, step := range p.Steps {
		for _, call := range step.ToolCalls {
			if call.ApprovalReason == nil || call.Result != nil {
				continue
			}
			var reason string
			_ = json.Unmarshal(call.ApprovalReason, &reason) // null leaves "".
			pending = append(pending, PendingApproval{ID: call.ID, Tool: call.Name, Arguments: call.Arguments, Reason: reason})
		}
	}

	return pending
}

// withResults returns a copy of p whose calls carry results.
func (p pausedRow) withResults(results []ToolResult) pausedRow {
	steps := make([]storedStep, len(p.Steps))
	for i, step := range p.Steps {
		calls := make([]storedToolCall, len(step.ToolCalls))
		for j, call := range step.ToolCalls {
			for _, result := range results {
				if result.ID == call.ID {
					call = call.withResult(result)
				}
			}
			calls[j] = call
		}
		step.ToolCalls = calls
		steps[i] = step
	}
	p.Steps = steps

	return p
}

func (c storedToolCall) withResult(result ToolResult) storedToolCall {
	text := result.Result
	c.Result, c.Failed, c.Denied = &text, result.Failed, result.Denied

	return c
}

// approvalReasonJSON is a call's approval_reason: its reason, or null.
func approvalReasonJSON(reason string) json.RawMessage {
	if reason == "" {
		return json.RawMessage("null")
	}
	encoded, _ := json.Marshal(reason)

	return encoded
}

// pausedTurn returns the conversation's newest assistant message if it
// waits for approval.
func (conversationStore) pausedTurn(ctx context.Context, conversationID string) (pausedRow, error) {
	type row struct {
		ID      string
		Content string
		Steps   string
		Usage   string
		Status  string
	}
	rows, err := db.Table(messagesTable).
		Where("conversation_id", "=", conversationID).Where("role", "=", string(RoleAssistant)).
		OrderByDesc("id").Limit(1).Get[row](ctx)
	if err != nil {
		return pausedRow{}, err
	}
	if len(rows) == 0 || rows[0].Status != statusPaused {
		return pausedRow{}, ErrNothingPending
	}
	paused := pausedRow{ID: rows[0].ID, Content: rows[0].Content}
	if err := json.Unmarshal([]byte(rows[0].Steps), &paused.Steps); err != nil {
		return pausedRow{}, err
	}
	_ = json.Unmarshal([]byte(rows[0].Usage), &paused.Usage) // PHP may store [] for no usage.

	return paused, nil
}

// updatePaused stores the paused message's decided calls with status and,
// once the model answered, the continuation's steps after them.
func (conversationStore) updatePaused(ctx context.Context, conversationID string, paused pausedRow, continuation *Response, status string) error {
	steps, content, usage := paused.Steps, paused.Content, paused.Usage
	if continuation != nil {
		if len(continuation.Steps) > 0 {
			steps = append(append([]storedStep{}, steps...), stepsFor(continuation)...)
		}
		content = cmp.Or(continuation.Text, content)
		usage = usage.add(continuation.Usage)
	}
	encodedSteps, err := json.Marshal(steps)
	if err != nil {
		return err
	}
	encodedUsage, err := json.Marshal(usage)
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	if _, err := db.Table(messagesTable).Where("id", "=", paused.ID).Update(ctx, db.Values{
		"content": content, "steps": string(encodedSteps), "usage": string(encodedUsage), "status": status, "updated_at": now,
	}); err != nil {
		return err
	}
	_, err = db.Table(conversationsTable).Where("id", "=", conversationID).Update(ctx, db.Values{"updated_at": now})

	return err
}
