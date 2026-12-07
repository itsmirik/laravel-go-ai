package ai

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"time"

	"go.laravel.com/db"
)

const (
	conversationsTable = "agent_conversations"
	messagesTable      = "agent_conversation_messages"
	statusCompleted    = "completed"
	statusPaused       = "paused"
)

// ConversationsMigration creates the tables remembered conversations are
// stored in, the same tables laravel/ai uses, so a PHP and a Go application
// may share them. List it in laravel.Options.Migrations:
//
//	Migrations: append(migrations.All, ai.ConversationsMigration),
var ConversationsMigration = db.Migration{
	Name: "2026_01_11_000001_create_agent_conversations_table",
	Run: func(ctx context.Context) error {
		schema := db.From(ctx).Schema()
		if err := schema.Create(ctx, conversationsTable, func(table *db.Blueprint) {
			table.String("id").Length(36)
			table.Primary("id")
			table.String("participant_type").Nullable()
			table.BigInteger("participant_id").Unsigned().Nullable()
			table.String("title")
			table.Timestamps()
			table.Index("participant_type", "participant_id", "updated_at").Name("participant_updated_at_index")
		}); err != nil {
			return err
		}

		return schema.Create(ctx, messagesTable, func(table *db.Blueprint) {
			table.String("id").Length(36)
			table.Primary("id")
			table.String("conversation_id").Length(36)
			table.Index("conversation_id")
			table.String("participant_type").Nullable()
			table.BigInteger("participant_id").Unsigned().Nullable()
			table.String("agent")
			table.String("role").Length(25)
			table.Text("content")
			table.Text("attachments")
			table.LongText("steps")
			table.Text("usage")
			table.Text("meta")
			table.String("status").Length(25)
			table.Timestamps()
			table.Index("conversation_id", "participant_type", "participant_id", "updated_at").Name("conversation_index")
			table.Index("participant_type", "participant_id", "agent").Name("participant_index")
		})
	},
}

// storedStep is one step of an assistant message, in laravel/ai's format.
type storedStep struct {
	Content           string           `json:"content"`
	ToolCalls         []storedToolCall `json:"tool_calls"`
	Reasoning         *string          `json:"reasoning"`
	ReplayBlocks      []any            `json:"replay_blocks"`
	ProviderToolCalls []any            `json:"provider_tool_calls"`
}

// storedToolCall is a tool call with its result, when it has one.
type storedToolCall struct {
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
	ResultID  *string         `json:"result_id"`
	Result    *string         `json:"result,omitempty"`
	Failed    bool            `json:"failed,omitempty"`
	Denied    bool            `json:"denied,omitempty"`
	// ApprovalReason is present, possibly null, on a call that waited for
	// approval, as laravel/ai marks it.
	ApprovalReason json.RawMessage `json:"approval_reason,omitempty"`
}

type messageRow struct {
	ID      string
	Role    string
	Content string
	Steps   string
}

// conversationStore keeps conversations in the database of the context's
// application.
type conversationStore struct{}

func (conversationStore) latestConversationID(ctx context.Context, participantType string, participantID int64, agent string) (string, error) {
	ids, err := db.Table(messagesTable).
		Where("participant_type", "=", participantType).
		Where("participant_id", "=", participantID).
		Where("agent", "=", agent).
		OrderByDesc("id").Limit(1).
		Pluck[string](ctx, "conversation_id")
	if err != nil || len(ids) == 0 {
		return "", err
	}

	return ids[0], nil
}

// verifyOwner fails unless the conversation exists and belongs to the
// participant.
func (conversationStore) verifyOwner(ctx context.Context, id string, participantType *string, participantID *int64) error {
	type owner struct {
		ParticipantType *string
		ParticipantID   *int64
	}
	found, err := db.Table(conversationsTable).Where("id", "=", id).First[owner](ctx)
	var missing *db.NotFoundError
	if errors.As(err, &missing) {
		return ErrConversationNotFound
	}
	if err != nil {
		return err
	}
	if !equalPointers(found.ParticipantType, participantType) || !equalPointers(found.ParticipantID, participantID) {
		return ErrConversationNotOwned
	}

	return nil
}

func equalPointers[T comparable](a, b *T) bool {
	if a == nil || b == nil {
		return a == b
	}

	return *a == *b
}

func (conversationStore) storeConversation(ctx context.Context, open *rememberedConversation, title string) (string, error) {
	id := newID()
	now := time.Now().UTC()

	return id, db.Table(conversationsTable).Insert(ctx, db.Values{
		"id": id, "participant_type": open.participantType, "participant_id": open.participantID,
		"title": title, "created_at": now, "updated_at": now,
	})
}

func (s conversationStore) storeUserMessage(ctx context.Context, open *rememberedConversation, prompt string) error {
	return s.insertMessage(ctx, open, db.Values{
		"role": string(RoleUser), "content": prompt, "steps": "[]", "usage": "[]", "meta": "[]",
	})
}

func (s conversationStore) storeAssistantMessage(ctx context.Context, open *rememberedConversation, response *Response) error {
	steps, err := json.Marshal(stepsFor(response))
	if err != nil {
		return err
	}
	usage, err := json.Marshal(response.Usage)
	if err != nil {
		return err
	}
	meta, err := json.Marshal(map[string]string{"provider": response.Provider, "model": response.Model})
	if err != nil {
		return err
	}

	return s.insertMessage(ctx, open, db.Values{
		"role": string(RoleAssistant), "content": response.Text, "steps": string(steps), "usage": string(usage), "meta": string(meta),
		"status": statusFor(response),
	})
}

func (conversationStore) insertMessage(ctx context.Context, open *rememberedConversation, values db.Values) error {
	now := time.Now().UTC()
	row := db.Values{
		"id": newID(), "conversation_id": open.id, "participant_type": open.participantType,
		"participant_id": open.participantID, "agent": open.agent, "attachments": "[]",
		"status": statusCompleted, "created_at": now, "updated_at": now,
	}
	for key, value := range values {
		row[key] = value
	}
	if err := db.Table(messagesTable).Insert(ctx, row); err != nil {
		return err
	}
	_, err := db.Table(conversationsTable).Where("id", "=", open.id).Update(ctx, db.Values{"updated_at": now})

	return err
}

// statusFor is a stored assistant message's status.
func statusFor(response *Response) string {
	if len(response.PendingApprovals) > 0 {
		return statusPaused
	}

	return statusCompleted
}

// stepsFor is a response's steps in laravel/ai's format, each tool call
// carrying its result or, while it waits for approval, its reason.
func stepsFor(response *Response) []storedStep {
	if len(response.Steps) == 0 {
		return []storedStep{newStoredStep(response.Text, nil, nil, nil)}
	}
	steps := make([]storedStep, 0, len(response.Steps))
	for _, step := range response.Steps {
		steps = append(steps, newStoredStep(step.Text, step.ToolCalls, step.ToolResults, response.PendingApprovals))
	}

	return steps
}

func newStoredStep(text string, calls []ToolCall, results []ToolResult, pending []PendingApproval) storedStep {
	stored := storedStep{Content: text, ToolCalls: []storedToolCall{}, ReplayBlocks: []any{}, ProviderToolCalls: []any{}}
	for _, call := range calls {
		arguments := call.Arguments
		if len(arguments) == 0 {
			arguments = json.RawMessage("{}")
		}
		entry := storedToolCall{ID: call.ID, Name: call.Name, Arguments: arguments}
		if i := slices.IndexFunc(results, func(r ToolResult) bool { return r.ID == call.ID }); i >= 0 {
			entry = entry.withResult(results[i])
		}
		if i := slices.IndexFunc(pending, func(p PendingApproval) bool { return p.ID == call.ID }); i >= 0 {
			entry.ApprovalReason = approvalReasonJSON(pending[i].Reason)
		}
		stored.ToolCalls = append(stored.ToolCalls, entry)
	}

	return stored
}

// latestMessages returns the conversation's newest stored messages, oldest
// first, as messages for the model.
func (conversationStore) latestMessages(ctx context.Context, id string, limit int) ([]Message, error) {
	rows, err := db.Table(messagesTable).Where("conversation_id", "=", id).OrderByDesc("id").Limit(limit).Get[messageRow](ctx)
	if err != nil {
		return nil, err
	}
	slices.Reverse(rows)
	var messages []Message
	for _, row := range rows {
		if row.Role == string(RoleUser) {
			messages = append(messages, UserMessage(row.Content))

			continue
		}
		turn, err := assistantTurn(row)
		if err != nil {
			return nil, err
		}
		messages = append(messages, turn...)
	}

	return messages, nil
}

// assistantTurn rebuilds an assistant message's steps as messages: each
// step's text and answered tool calls, then their results.
func assistantTurn(row messageRow) ([]Message, error) {
	var steps []storedStep
	if err := json.Unmarshal([]byte(row.Steps), &steps); err != nil {
		return nil, err
	}
	if len(steps) == 0 {
		return []Message{AssistantMessage(row.Content)}, nil
	}
	var messages []Message
	for _, step := range steps {
		message := AssistantMessage(step.Content)
		var results []ToolResult
		for _, call := range step.ToolCalls {
			if call.Result == nil {
				continue // A call without a result can't be replayed: the model would wait for its answer.
			}
			message.ToolCalls = append(message.ToolCalls, ToolCall{ID: call.ID, Name: call.Name, Arguments: call.Arguments})
			results = append(results, ToolResult{ID: call.ID, Name: call.Name, Result: *call.Result, Failed: call.Failed, Denied: call.Denied})
		}
		if message.Content != "" || len(message.ToolCalls) > 0 {
			messages = append(messages, message)
		}
		if len(results) > 0 {
			messages = append(messages, Message{Role: RoleTool, ToolResults: results})
		}
	}

	return messages, nil
}
