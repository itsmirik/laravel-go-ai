package ai

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"unicode/utf8"
)

const (
	// maxConversationMessages is how many stored messages a conversation
	// sends to the model, as laravel/ai sends.
	maxConversationMessages = 100
	// titleLength is the longest title a conversation gets from its first
	// prompt.
	titleLength = 50
)

var (
	// ErrConversationNotFound is returned when a prompt continues a
	// conversation that doesn't exist.
	ErrConversationNotFound = errors.New("ai: the conversation doesn't exist")
	// ErrConversationNotOwned is returned when a prompt continues a
	// conversation as someone other than its participant.
	ErrConversationNotOwned = errors.New("ai: the conversation belongs to someone else")
)

// conversation is how a prompt is remembered.
type conversation struct {
	id          string
	participant any
	// last continues the participant's newest conversation with the agent.
	last bool
}

// ForUser starts a new conversation with user, such as the authenticated
// user, and stores the prompt and the answer in the database. The response's
// ConversationID continues it with [Continue]. user is a model with an
// integer ID field:
//
//	response, err := ai.Prompt(ctx, agents.SalesCoach{}, prompt, ai.ForUser(user))
//
// Remembered conversations need [ConversationsMigration].
func ForUser(user any) Option { return ForParticipant(user) }

// ForParticipant starts a new conversation with participant, such as a team.
// See [ForUser].
func ForParticipant(participant any) Option {
	return func(o *promptOptions) { o.conversation = &conversation{participant: participant} }
}

// Continue continues the stored conversation id as participant, sending its
// messages so far to the model. participant may be nil for a conversation
// without one. Continue fails with [ErrConversationNotOwned] if the
// conversation belongs to someone else, so an id taken from a request can't
// reach another user's conversation.
func Continue(id string, participant any) Option {
	return func(o *promptOptions) { o.conversation = &conversation{id: id, participant: participant} }
}

// ContinueOrStart continues the conversation id, or starts a new one with
// participant when id is empty.
func ContinueOrStart(id string, participant any) Option {
	if id == "" {
		return ForParticipant(participant)
	}

	return Continue(id, participant)
}

// ContinueLastConversation continues participant's newest conversation with
// the agent, or starts one if there is none.
func ContinueLastConversation(participant any) Option {
	return func(o *promptOptions) { o.conversation = &conversation{participant: participant, last: true} }
}

// participantKeys returns the type and ID a participant is stored under, such
// as "models.User" and 7, or nils for no participant.
func participantKeys(participant any) (*string, *int64, error) {
	if participant == nil {
		return nil, nil, nil
	}
	value := reflect.ValueOf(participant)
	for value.Kind() == reflect.Pointer {
		if value.IsNil() {
			return nil, nil, nil
		}
		value = value.Elem()
	}
	if value.Kind() != reflect.Struct {
		return nil, nil, fmt.Errorf("ai: a conversation participant must be a model struct, not %T", participant)
	}
	field := value.FieldByName("ID")
	if !field.IsValid() || !field.CanInt() && !field.CanUint() {
		return nil, nil, fmt.Errorf("ai: a conversation participant needs an integer ID field, and %T has none", participant)
	}
	id := int64(0)
	if field.CanInt() {
		id = field.Int()
	} else {
		id = int64(field.Uint())
	}
	kind := value.Type().String()

	return &kind, &id, nil
}

// agentName is the name a conversation stores its agent under, such as
// "agents.SalesCoach".
func agentName(agent Agent) string {
	return strings.TrimPrefix(reflect.TypeOf(agent).String(), "*")
}

// titleFor is a conversation's title: its first prompt, cut at a word to at
// most 50 characters, as laravel/ai titles conversations when it doesn't
// generate titles.
func titleFor(prompt string) string {
	prompt = strings.TrimSpace(prompt)
	if utf8.RuneCountInString(prompt) <= titleLength {
		return prompt
	}
	cut := string([]rune(prompt)[:titleLength])
	if space := strings.LastIndexAny(cut, " \t\n"); space > 0 {
		cut = cut[:space]
	}

	return strings.TrimRight(cut, " \t\n.,;:") + "..."
}

// rememberedConversation is a conversation resolved for one prompt.
type rememberedConversation struct {
	id              string
	isNew           bool
	participantType *string
	participantID   *int64
	agent           string
}

// openConversation resolves the prompt's conversation and loads its
// messages, or returns nil when the prompt isn't remembered.
func openConversation(ctx context.Context, agent Agent, options promptOptions) (*rememberedConversation, []Message, error) {
	c := options.conversation
	if c == nil {
		return nil, nil, nil
	}
	if len(options.messages) > 0 {
		return nil, nil, errors.New("ai: a remembered conversation loads its own messages, so it can't also take WithMessages")
	}
	kind, id, err := participantKeys(c.participant)
	if err != nil {
		return nil, nil, err
	}
	open := &rememberedConversation{id: c.id, participantType: kind, participantID: id, agent: agentName(agent)}
	store := conversationStore{}
	if c.last && kind != nil {
		if open.id, err = store.latestConversationID(ctx, *kind, *id, open.agent); err != nil {
			return nil, nil, err
		}
	}
	if open.id == "" {
		open.isNew = true

		return open, nil, nil
	}
	if err := store.verifyOwner(ctx, open.id, kind, id); err != nil {
		return nil, nil, err
	}
	messages, err := store.latestMessages(ctx, open.id, maxConversationMessages)

	return open, messages, err
}

// remember stores the prompt and its response in the conversation and
// returns a copy of response that carries the conversation's id.
func remember(ctx context.Context, open *rememberedConversation, prompt string, response *Response) (*Response, error) {
	store := conversationStore{}
	if open.isNew {
		id, err := store.storeConversation(ctx, open, titleFor(prompt))
		if err != nil {
			return nil, err
		}
		open.id, open.isNew = id, false
	}
	if err := store.storeUserMessage(ctx, open, prompt); err != nil {
		return nil, err
	}
	if err := store.storeAssistantMessage(ctx, open, response); err != nil {
		return nil, err
	}
	remembered := *response
	remembered.ConversationID = open.id

	return &remembered, nil
}
