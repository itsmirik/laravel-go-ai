package ai

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"go.laravel.com/httpclient"
)

// Errors that make a prompt fail over to the next provider in
// [Options.Failover]. Match them with errors.Is.
var (
	// ErrRateLimited is a 429 from the provider.
	ErrRateLimited = errors.New("rate limited")
	// ErrProviderOverloaded is an overloaded or unreachable provider.
	ErrProviderOverloaded = errors.New("provider overloaded")
	// ErrInsufficientCredits is an account out of credits.
	ErrInsufficientCredits = errors.New("insufficient credits")
	// ErrInvalidAPIKey is a key the provider rejected. It doesn't fail over.
	ErrInvalidAPIKey = errors.New("invalid API key")
)

// overloadedStatuses are the statuses laravel/ai treats as an overloaded
// provider.
var overloadedStatuses = []int{502, 503, 504, 520, 522, 524, 529}

// ProviderError is a failed request to a provider.
type ProviderError struct {
	Provider string
	// Status is the HTTP status, or 0 when the provider couldn't be reached.
	Status int
	// Message is the provider's error message, when it sent one.
	Message string
	// Response is the provider's response, when there was one.
	Response *httpclient.Response
	kind     error
	cause    error
}

func (e *ProviderError) Error() string {
	reason := e.Message
	if reason == "" && e.cause != nil {
		reason = e.cause.Error()
	}
	if e.kind != nil {
		return fmt.Sprintf("ai: %s: %s: %s", e.Provider, e.kind, reason)
	}

	if e.Status == 0 {
		return fmt.Sprintf("ai: %s: %s", e.Provider, reason)
	}

	return fmt.Sprintf("ai: %s returned %d: %s", e.Provider, e.Status, reason)
}

// Is reports whether the error is ErrRateLimited, ErrProviderOverloaded,
// ErrInsufficientCredits, or ErrInvalidAPIKey.
func (e *ProviderError) Is(target error) bool { return e.kind != nil && e.kind == target }

func (e *ProviderError) Unwrap() error { return e.cause }

// failsOver reports whether err moves a prompt to the next provider.
func failsOver(err error) bool {
	return errors.Is(err, ErrRateLimited) || errors.Is(err, ErrProviderOverloaded) || errors.Is(err, ErrInsufficientCredits)
}

// providerError turns a failed request into a [ProviderError], or returns
// nil when the response succeeded.
func providerError(provider string, res *httpclient.Response, err error) error {
	if err != nil {
		return &ProviderError{Provider: provider, kind: ErrProviderOverloaded, cause: err}
	}
	if res.Successful() {
		return nil
	}

	return statusError(provider, res.Status, res.Body, res)
}

// statusError is the [ProviderError] for a response with an error status.
func statusError(provider string, status int, body []byte, res *httpclient.Response) error {
	e := &ProviderError{Provider: provider, Status: status, Message: errorMessage(body), Response: res}
	switch {
	case status == 401:
		e.kind = ErrInvalidAPIKey
	case status == 402:
		e.kind = ErrInsufficientCredits
	case status == 429:
		e.kind = ErrRateLimited
	case slices.Contains(overloadedStatuses, status):
		e.kind = ErrProviderOverloaded
	}

	return e
}

// errorMessage reads the message of an error body shaped like
// {"error": {"message": "..."}} or {"error": "..."}.
func errorMessage(body []byte) string {
	var shaped struct {
		Error json.RawMessage `json:"error"`
	}
	if json.Unmarshal(body, &shaped) != nil || len(shaped.Error) == 0 {
		return ""
	}
	var nested struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(shaped.Error, &nested) == nil && nested.Message != "" {
		return nested.Message
	}
	var text string
	if json.Unmarshal(shaped.Error, &text) == nil {
		return text
	}

	return ""
}
