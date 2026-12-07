package ai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"go.laravel.com/db"
	"go.laravel.com/httpclienttest"

	ai "github.com/itsmirik/laravel-go-ai"
)

type refundInput struct {
	Order  int `json:"order" jsonschema:"The order number"`
	Amount int `json:"amount" jsonschema:"The amount in dollars"`
}

// refunds counts refunds and remembers the last refunded amount.
type refunds struct {
	count      atomic.Int32
	lastAmount atomic.Int32
}

func (r *refunds) tool() ai.Tool {
	return ai.NewTool("refund", "Refunds an order.", func(_ context.Context, in refundInput) (string, error) {
		r.count.Add(1)
		r.lastAmount.Store(int32(in.Amount))
		return fmt.Sprintf("Refunded order %d", in.Order), nil
	})
}

// anthropicToolUses is an Anthropic reply that calls several tools in one step.
func anthropicToolUses(calls ...map[string]any) httpclienttest.Response {
	var content []map[string]any
	for _, call := range calls {
		content = append(content, map[string]any{"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["input"]})
	}
	return httpclienttest.JSON(map[string]any{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
		"content": content, "stop_reason": "tool_use",
		"usage": map[string]int{"input_tokens": 10, "output_tokens": 5},
	})
}

func refundCall(id string, amount int) map[string]any {
	return map[string]any{"id": id, "name": "refund", "input": map[string]any{"order": 42, "amount": amount}}
}

type storedStatus struct {
	Role   string
	Status string
	Steps  string
}

func assistantRows(t *testing.T, ctx context.Context, conversationID string) []storedStatus {
	t.Helper()
	rows, err := db.Table("agent_conversation_messages").Where("conversation_id", "=", conversationID).Where("role", "=", "assistant").OrderBy("id").Get[storedStatus](ctx)
	if err != nil {
		t.Fatal(err)
	}

	return rows
}

// pauseForRefund prompts an agent whose refund tool needs approval, which the
// model calls, and returns the paused response.
func pauseForRefund(t *testing.T, fake *httpclienttest.Fake, ctx context.Context, r *refunds, replies ...httpclienttest.Answer) (*ai.Response, toolAgent) {
	t.Helper()
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(append([]httpclienttest.Answer{anthropicToolUses(refundCall("toolu_1", 30))}, replies...)...))
	agent := toolAgent{tools: []ai.Tool{ai.RequireApproval(r.tool(), "Refunds move real money.")}}
	response, err := ai.Prompt(ctx, agent, "Refund order 42", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	return response, agent
}

func TestGatedToolPausesTheRun(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}

	response, _ := pauseForRefund(t, fake, ctx, r)

	if r.count.Load() != 0 {
		t.Fatal("the tool ran without approval")
	}
	fake.AssertSentCount(1)
	if len(response.PendingApprovals) != 1 {
		t.Fatalf("pending approvals = %+v", response.PendingApprovals)
	}
	pending := response.PendingApprovals[0]
	if pending.ID != "toolu_1" || pending.Tool != "refund" || pending.Reason != "Refunds move real money." || !strings.Contains(string(pending.Arguments), `"amount":30`) {
		t.Fatalf("pending = %+v", pending)
	}
	rows := assistantRows(t, ctx, response.ConversationID)
	if len(rows) != 1 || rows[0].Status != "paused" || !strings.Contains(rows[0].Steps, `"approval_reason":"Refunds move real money."`) {
		t.Fatalf("stored rows = %+v", rows)
	}
}

func TestUngatedToolsInTheSameStepStillRun(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	fake.Respond("api.anthropic.com/*", anthropicToolUses(
		map[string]any{"id": "toolu_0", "name": "random_number", "input": map[string]any{"min": 1, "max": 5}},
		refundCall("toolu_1", 30),
	))
	agent := toolAgent{tools: []ai.Tool{randomNumber, ai.RequireApproval(r.tool(), "")}}

	response, err := ai.Prompt(ctx, agent, "Both", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	results := response.Steps[0].ToolResults
	if len(results) != 1 || results[0].ID != "toolu_0" || len(response.PendingApprovals) != 1 || r.count.Load() != 0 {
		t.Fatalf("results = %+v, pending = %+v", results, response.PendingApprovals)
	}
}

func TestApprovingRunsTheToolAndContinues(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	paused, agent := pauseForRefund(t, fake, ctx, r, anthropicText("Done, order 42 is refunded."))

	response, err := ai.Resume(ctx, agent, ai.Decisions{"toolu_1": ai.Approve()}, ai.Continue(paused.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	if r.count.Load() != 1 || response.Text != "Done, order 42 is refunded." || response.ConversationID != paused.ConversationID {
		t.Fatalf("count = %d, response = %+v", r.count.Load(), response)
	}
	body, _ := json.Marshal(anthropicMessages(t, fake, 1))
	if !strings.Contains(string(body), `"tool_use_id":"toolu_1"`) || !strings.Contains(string(body), "Refunded order 42") {
		t.Fatalf("continuation lacks the tool result: %s", body)
	}
	rows := assistantRows(t, ctx, paused.ConversationID)
	if len(rows) != 1 || rows[0].Status != "completed" || !strings.Contains(rows[0].Steps, `"result":"Refunded order 42"`) || !strings.Contains(rows[0].Steps, "Done, order 42 is refunded.") {
		t.Fatalf("stored rows = %+v", rows)
	}
}

func TestRejectingEndsTheTurnWithoutAskingTheModel(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	paused, agent := pauseForRefund(t, fake, ctx, r)

	response, err := ai.Resume(ctx, agent, ai.RejectAll(""), ai.Continue(paused.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	fake.AssertSentCount(1)
	if r.count.Load() != 0 || response.Text != "" || len(response.PendingApprovals) != 0 {
		t.Fatalf("count = %d, response = %+v", r.count.Load(), response)
	}
	rows := assistantRows(t, ctx, paused.ConversationID)
	if rows[0].Status != "completed" || !strings.Contains(rows[0].Steps, `"result":"The user rejected this tool call."`) || !strings.Contains(rows[0].Steps, `"denied":true`) {
		t.Fatalf("stored rows = %+v", rows)
	}
}

func TestRejectingWithAReasonTellsTheModel(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	paused, agent := pauseForRefund(t, fake, ctx, r, anthropicText("Understood, no refund."))

	response, err := ai.Resume(ctx, agent, ai.Decisions{"toolu_1": ai.Reject("Refunds need a manager.")}, ai.Continue(paused.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	body, _ := json.Marshal(anthropicMessages(t, fake, 1))
	if response.Text != "Understood, no refund." || !strings.Contains(string(body), "Refunds need a manager.") || r.count.Load() != 0 {
		t.Fatalf("response = %+v, body = %s", response, body)
	}
}

func TestEditingChangesTheArguments(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	paused, agent := pauseForRefund(t, fake, ctx, r, anthropicText("Refunded $10."))

	_, err := ai.Resume(ctx, agent, ai.Decisions{"toolu_1": ai.Edit(map[string]any{"order": 42, "amount": 10})}, ai.Continue(paused.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	if r.count.Load() != 1 || r.lastAmount.Load() != 10 {
		t.Fatalf("refunded %d time(s), last amount %d", r.count.Load(), r.lastAmount.Load())
	}
}

func TestDecisionsMustMatchThePendingCalls(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	paused, agent := pauseForRefund(t, fake, ctx, &refunds{})

	for name, decisions := range map[string]ai.Decisions{
		"unknown id": {"toolu_9": ai.Approve()},
		"missing id": {},
	} {
		_, err := ai.Resume(ctx, agent, decisions, ai.Continue(paused.ConversationID, mirik))
		var mismatch *ai.ApprovalMismatchError
		if !errors.As(err, &mismatch) || len(mismatch.Pending) != 1 || mismatch.Pending[0].ID != "toolu_1" {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
	fake.AssertSentCount(1)
}

func TestResumeNeedsSomethingPending(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	fake.Respond("api.anthropic.com/*", anthropicText("Hi."))
	done, err := ai.Prompt(ctx, salesCoach{}, "Hi", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	_, err = ai.Resume(ctx, salesCoach{}, ai.ApproveAll(), ai.Continue(done.ConversationID, mirik))

	if !errors.Is(err, ai.ErrNothingPending) {
		t.Fatalf("err = %v, want ErrNothingPending", err)
	}
}

func TestResumeNeedsAConversation(t *testing.T) {
	app, _ := conversationApp(t)

	_, err := ai.Resume(app.Context(), salesCoach{}, ai.ApproveAll())

	if err == nil || !strings.Contains(err.Error(), "Continue") {
		t.Fatalf("err = %v, want one naming Continue", err)
	}
}

func TestRequireApprovalIfGatesOnlyMatchingCalls(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	r := &refunds{}
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		anthropicToolUses(refundCall("toolu_1", 30)),
		anthropicText("Refunded."),
		anthropicToolUses(refundCall("toolu_2", 500)),
	))
	gated := ai.RequireApprovalIf(r.tool(), func(_ context.Context, in refundInput) (string, bool) {
		return "Refunds over $100 need approval.", in.Amount > 100
	})
	agent := toolAgent{tools: []ai.Tool{gated}}

	small, err := ai.Prompt(ctx, agent, "Refund $30", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}
	big, err := ai.Prompt(ctx, agent, "Refund $500", ai.Continue(small.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	if len(small.PendingApprovals) != 0 || r.count.Load() != 1 {
		t.Fatalf("the small refund was gated: %+v", small.PendingApprovals)
	}
	if len(big.PendingApprovals) != 1 || big.PendingApprovals[0].Reason != "Refunds over $100 need approval." {
		t.Fatalf("the big refund wasn't gated: %+v", big.PendingApprovals)
	}
}

func TestAResolvedApprovalIsReplayedLater(t *testing.T) {
	app, fake := conversationApp(t)
	ctx := app.Context()
	paused, agent := pauseForRefund(t, fake, ctx, &refunds{}, anthropicText("Refunded."), anthropicText("You're welcome."))
	if _, err := ai.Resume(ctx, agent, ai.ApproveAll(), ai.Continue(paused.ConversationID, mirik)); err != nil {
		t.Fatal(err)
	}

	if _, err := ai.Prompt(ctx, agent, "Thanks", ai.Continue(paused.ConversationID, mirik)); err != nil {
		t.Fatal(err)
	}

	body, _ := json.Marshal(anthropicMessages(t, fake, 2))
	for _, want := range []string{"Refund order 42", `"tool_use_id":"toolu_1"`, "Refunded order 42", "Refunded.", "Thanks"} {
		if !strings.Contains(string(body), want) {
			t.Fatalf("history lacks %q: %s", want, body)
		}
	}
}

func TestPausingWorksWithoutAConversation(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicToolUses(refundCall("toolu_1", 30)))
	r := &refunds{}

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{ai.RequireApproval(r.tool(), "")}}, "Refund")

	if err != nil || len(response.PendingApprovals) != 1 || r.count.Load() != 0 {
		t.Fatalf("response = %+v, err = %v", response, err)
	}
}

func TestStreamedRunsPauseToo(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", sse(
		obj{"type": "message_start", "message": obj{"usage": obj{"input_tokens": 3}}},
		obj{"type": "content_block_start", "index": 0, "content_block": obj{"type": "tool_use", "id": "toolu_1", "name": "refund"}},
		obj{"type": "content_block_delta", "index": 0, "delta": obj{"type": "input_json_delta", "partial_json": `{"order":42,"amount":30}`}},
		obj{"type": "content_block_stop", "index": 0},
		obj{"type": "message_delta", "delta": obj{"stop_reason": "tool_use"}, "usage": obj{"output_tokens": 2}},
	))
	r := &refunds{}
	agent := toolAgent{tools: []ai.Tool{ai.RequireApproval(r.tool(), "")}}

	var final *ai.Response
	for _, err := range ai.Stream(app.Context(), agent, "Refund", ai.ForUser(mirik), ai.Then(func(res *ai.Response) { final = res })) {
		if err != nil {
			t.Fatal(err)
		}
	}

	if final == nil || len(final.PendingApprovals) != 1 || r.count.Load() != 0 {
		t.Fatalf("final = %+v", final)
	}
	if rows := assistantRows(t, app.Context(), final.ConversationID); rows[0].Status != "paused" {
		t.Fatalf("stored rows = %+v", rows)
	}
}
