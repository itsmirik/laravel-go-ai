package ai_test

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/db"
	"go.laravel.com/db/sqlite"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"

	ai "github.com/itsmirik/laravel-go-ai"
)

// User stands in for an application's user model.
type User struct {
	ID    int64
	Email string
}

var mirik = &User{ID: 7, Email: "mirik@example.com"}

// conversationApp starts an application with the AI package, an in-memory
// database holding the conversation tables, and a faked Anthropic API.
func conversationApp(t *testing.T) (*laraveltest.Client, *httpclienttest.Fake) {
	t.Helper()
	options := laravel.Options{
		Config:     laraveltest.Config(),
		Drivers:    []db.Driver{sqlite.Driver},
		Migrations: []db.Migration{ai.ConversationsMigration},
		Packages:   []laravel.Package{ai.New().Configure(withDefault("anthropic"))},
	}
	options.Config.Database.URL = "sqlite::memory:"
	app := laraveltest.New(t, options, laraveltest.RefreshDatabase)

	return app, httpclienttest.New(app)
}

type storedMessage struct {
	ConversationID  string
	ParticipantType *string
	ParticipantID   *int64
	Agent           string
	Role            string
	Content         string
	Steps           string
	Status          string
}

func storedMessages(t *testing.T, ctx context.Context, conversationID string) []storedMessage {
	t.Helper()
	rows, err := db.Table("agent_conversation_messages").Where("conversation_id", "=", conversationID).OrderBy("id").Get[storedMessage](ctx)
	if err != nil {
		t.Fatal(err)
	}

	return rows
}

// anthropicMessages returns the messages of the index-th request to Anthropic.
func anthropicMessages(t *testing.T, fake *httpclienttest.Fake, index int) []map[string]any {
	t.Helper()
	var messages []map[string]any
	for _, m := range requestBody(t, fake, index)["messages"].([]any) {
		messages = append(messages, m.(map[string]any))
	}

	return messages
}

func TestForUserStartsAStoredConversation(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Lead with the value, then the price."))
	ctx := app.Context()

	response, err := ai.Prompt(ctx, salesCoach{}, "How should I open a call with a new lead about pricing?", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	if response.ConversationID == "" {
		t.Fatal("the response has no conversation id")
	}
	title, err := db.Table("agent_conversations").Where("id", "=", response.ConversationID).Value[string](ctx, "title")
	if err != nil {
		t.Fatal(err)
	}
	if title != "How should I open a call with a new lead about..." {
		t.Fatalf("title = %q", title)
	}
	messages := storedMessages(t, ctx, response.ConversationID)
	if len(messages) != 2 || messages[0].Role != "user" || messages[1].Role != "assistant" {
		t.Fatalf("messages = %+v", messages)
	}
	user, assistant := messages[0], messages[1]
	if user.Content != "How should I open a call with a new lead about pricing?" || assistant.Content != "Lead with the value, then the price." {
		t.Fatalf("messages = %+v", messages)
	}
	if *user.ParticipantType != "ai_test.User" || *user.ParticipantID != 7 || user.Agent != "ai_test.salesCoach" || assistant.Status != "completed" {
		t.Fatalf("user message = %+v", user)
	}
}

func TestContinueSendsTheConversationSoFar(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(anthropicText("First answer."), anthropicText("Second answer.")))
	ctx := app.Context()
	first, err := ai.Prompt(ctx, salesCoach{}, "First question", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	second, err := ai.Prompt(ctx, salesCoach{}, "Second question", ai.Continue(first.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	if second.ConversationID != first.ConversationID {
		t.Fatalf("conversation = %q, want %q", second.ConversationID, first.ConversationID)
	}
	sent := anthropicMessages(t, fake, 1)
	body, _ := json.Marshal(sent)
	firstAt, answerAt, secondAt := strings.Index(string(body), "First question"), strings.Index(string(body), "First answer."), strings.Index(string(body), "Second question")
	if len(sent) != 3 || firstAt < 0 || !(firstAt < answerAt && answerAt < secondAt) {
		t.Fatalf("second request messages = %s", body)
	}
	if got := len(storedMessages(t, ctx, first.ConversationID)); got != 4 {
		t.Fatalf("stored messages = %d, want 4", got)
	}
}

func TestContinueLastConversationPicksTheNewestForTheAgent(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Answer."))
	ctx := app.Context()
	if _, err := ai.Prompt(ctx, salesCoach{}, "Old", ai.ForUser(mirik)); err != nil {
		t.Fatal(err)
	}
	newest, err := ai.Prompt(ctx, salesCoach{}, "New", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ai.Prompt(ctx, toolAgent{}, "Other agent", ai.ForUser(mirik)); err != nil {
		t.Fatal(err)
	}

	response, err := ai.Prompt(ctx, salesCoach{}, "Again", ai.ContinueLastConversation(mirik))
	if err != nil {
		t.Fatal(err)
	}

	if response.ConversationID != newest.ConversationID {
		t.Fatalf("continued %q, want the newest %q", response.ConversationID, newest.ConversationID)
	}
}

func TestToolCallsAreStoredAndReplayed(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		anthropicToolUse("toolu_1", "random_number", map[string]any{"min": 1, "max": 10}),
		anthropicText("It's 7."),
		anthropicText("Still 7."),
	))
	ctx := app.Context()
	agent := toolAgent{tools: []ai.Tool{randomNumber}}
	first, err := ai.Prompt(ctx, agent, "Pick a number", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	assistant := storedMessages(t, ctx, first.ConversationID)[1]
	var steps []map[string]any
	if err := json.Unmarshal([]byte(assistant.Steps), &steps); err != nil {
		t.Fatal(err)
	}
	call := steps[0]["tool_calls"].([]any)[0].(map[string]any)
	if call["id"] != "toolu_1" || call["name"] != "random_number" || call["result"] != "7" {
		t.Fatalf("stored tool call = %v", call)
	}
	if _, err := ai.Prompt(ctx, agent, "Again?", ai.Continue(first.ConversationID, mirik)); err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(anthropicMessages(t, fake, 2))
	if !strings.Contains(string(body), `"tool_use_id":"toolu_1"`) || !strings.Contains(string(body), `"type":"tool_use"`) {
		t.Fatalf("history lacks the tool call and its result: %s", body)
	}
}

func TestConversationsReadMessagesStoredByPHP(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Answer."))
	ctx := app.Context()
	insert := func(table string, row db.Values) {
		if err := db.Table(table).Insert(ctx, row); err != nil {
			t.Fatal(err)
		}
	}
	insert("agent_conversations", db.Values{"id": "019a0000-0000-7000-8000-000000000001", "participant_type": nil, "participant_id": nil, "title": "From PHP", "created_at": "2026-12-01 10:00:00", "updated_at": "2026-12-01 10:00:00"})
	phpSteps := `[{"content":"","tool_calls":[{"id":"toolu_9","name":"random_number","arguments":{"max":3},"result_id":null,"result":"2"}],"reasoning":null,"replay_blocks":[],"provider_tool_calls":[]},{"content":"It's 2.","tool_calls":[],"reasoning":null,"replay_blocks":[],"provider_tool_calls":[]}]`
	for _, row := range []db.Values{
		{"id": "019a0000-0000-7000-8000-000000000002", "role": "user", "content": "Pick", "steps": "[]"},
		{"id": "019a0000-0000-7000-8000-000000000003", "role": "assistant", "content": "It's 2.", "steps": phpSteps},
	} {
		insert("agent_conversation_messages", db.Values{
			"id": row["id"], "conversation_id": "019a0000-0000-7000-8000-000000000001",
			"participant_type": nil, "participant_id": nil, "agent": "App\\Ai\\Agents\\Picker",
			"role": row["role"], "content": row["content"], "attachments": "[]", "steps": row["steps"],
			"usage": "[]", "meta": "[]", "status": "completed", "created_at": "2026-12-01 10:00:00", "updated_at": "2026-12-01 10:00:00",
		})
	}

	if _, err := ai.Prompt(ctx, salesCoach{}, "Again", ai.Continue("019a0000-0000-7000-8000-000000000001", nil)); err != nil {
		t.Fatal(err)
	}

	body, _ := json.Marshal(anthropicMessages(t, fake, 0))
	for _, want := range []string{`"Pick"`, `"tool_use_id":"toolu_9"`, `It's 2.`, `"Again"`} {
		if !strings.Contains(string(body), want) {
			t.Fatalf("history lacks %s: %s", want, body)
		}
	}
}

func TestStreamRemembersTheConversation(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicStream("Hello", " there"))
	ctx := app.Context()

	var conversationID string
	for event, err := range ai.Stream(ctx, salesCoach{}, "Hi", ai.ForUser(mirik), ai.Then(func(r *ai.Response) { conversationID = r.ConversationID })) {
		if err != nil {
			t.Fatal(err)
		}
		_ = event
	}

	if conversationID == "" {
		t.Fatal("the streamed response has no conversation id")
	}
	if messages := storedMessages(t, ctx, conversationID); len(messages) != 2 || messages[1].Content != "Hello there" {
		t.Fatalf("messages = %+v", messages)
	}
}

func TestFakedAgentsAreRememberedToo(t *testing.T) {
	app, _ := conversationApp(t)
	ctx := app.Context()
	ai.Fake[salesCoach](ctx, "Faked answer.")

	response, err := ai.Prompt(ctx, salesCoach{}, "Hi", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	if messages := storedMessages(t, ctx, response.ConversationID); len(messages) != 2 || messages[1].Content != "Faked answer." {
		t.Fatalf("messages = %+v", messages)
	}
}

func TestConversationCannotTakeOtherMessages(t *testing.T) {
	app, _ := conversationApp(t)

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi", ai.ForUser(mirik), ai.WithMessages(ai.UserMessage("earlier")))

	if err == nil {
		t.Fatal("a conversation accepted WithMessages")
	}
}

func TestForUserNeedsAnID(t *testing.T) {
	app, _ := conversationApp(t)

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi", ai.ForUser(struct{ Name string }{"x"}))

	if err == nil || !strings.Contains(err.Error(), "ID") {
		t.Fatalf("err = %v, want one about the missing ID", err)
	}
}

func TestPromptsWithoutAConversationStoreNothing(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText("Hi."))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")

	if err != nil || response.ConversationID != "" {
		t.Fatalf("response = %+v, err = %v", response, err)
	}
}

func TestContinueRefusesAnotherUsersConversation(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Secret plan."))
	ctx := app.Context()
	theirs, err := ai.Prompt(ctx, salesCoach{}, "My plan", ai.ForUser(mirik))
	if err != nil {
		t.Fatal(err)
	}

	_, err = ai.Prompt(ctx, salesCoach{}, "Show me", ai.Continue(theirs.ConversationID, &User{ID: 8}))

	if err == nil {
		t.Fatal("continued another user's conversation")
	}
	fake.AssertSentCount(1)
}

func TestContinueRefusesAnUnknownConversation(t *testing.T) {
	app, fake := conversationApp(t)

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi", ai.Continue("019a0000-0000-7000-8000-00000000dead", mirik))

	if err == nil {
		t.Fatal("continued a conversation that doesn't exist")
	}
	fake.AssertNothingSent()
}

func TestContinueOrStart(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Answer."))
	ctx := app.Context()

	started, err := ai.Prompt(ctx, salesCoach{}, "Hi", ai.ContinueOrStart("", mirik))
	if err != nil {
		t.Fatal(err)
	}
	continued, err := ai.Prompt(ctx, salesCoach{}, "Again", ai.ContinueOrStart(started.ConversationID, mirik))
	if err != nil {
		t.Fatal(err)
	}

	if started.ConversationID == "" || continued.ConversationID != started.ConversationID {
		t.Fatalf("started %q, continued %q", started.ConversationID, continued.ConversationID)
	}
}

func TestContinueLastConversationStartsOneWhenThereIsNone(t *testing.T) {
	app, fake := conversationApp(t)
	fake.Respond("api.anthropic.com/*", anthropicText("Answer."))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hi", ai.ContinueLastConversation(mirik))

	if err != nil || response.ConversationID == "" {
		t.Fatalf("response = %+v, err = %v", response, err)
	}
}
