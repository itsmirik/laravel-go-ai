// Command coach is a minimal Laravel for Go application with a sales coach
// agent that has a tool. Set ANTHROPIC_API_KEY (or AI_DEFAULT_PROVIDER and
// that provider's key), then:
//
//	go run ./examples/coach serve
//	curl 'localhost:8000/coach?prompt=How+do+I+close+a+deal'
//	curl -N 'localhost:8000/coach/stream?prompt=How+do+I+close+a+deal'
package main

import (
	"context"
	"fmt"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	ai "github.com/itsmirik/laravel-go-ai"
)

// SalesCoach is an agent: instructions, plus the tools it may call.
type SalesCoach struct{}

func (SalesCoach) Instructions() string {
	return "You are a sales coach. Look up the team's close rate before giving advice."
}

func (SalesCoach) Tools() []ai.Tool { return []ai.Tool{closeRate} }

// CloseRateInput is the close_rate tool's input. Its fields become the
// tool's JSON schema.
type CloseRateInput struct {
	Team string `json:"team" jsonschema:"The sales team, such as enterprise or smb"`
}

var closeRate = ai.NewTool("close_rate", "Returns a sales team's close rate this quarter.",
	func(_ context.Context, in CloseRateInput) (string, error) {
		return fmt.Sprintf("The %s team closes 23%% of deals.", in.Team), nil
	})

// Query is the query string both routes read.
type Query struct {
	Prompt string `json:"prompt"`
}

func routes(route *routing.Router, _ *config.Config) {
	route.Get("/coach", func(r *web.Request) *web.Response {
		q, err := r.Query[Query]()
		if err != nil {
			return web.Fail(err)
		}
		response, err := ai.Prompt(r, SalesCoach{}, q.Prompt)
		if err != nil {
			return web.Fail(err)
		}

		return web.JSON(map[string]any{"answer": response.Text, "usage": response.Usage})
	})

	route.Get("/coach/stream", func(r *web.Request) *web.Response {
		q, err := r.Query[Query]()
		if err != nil {
			return web.Fail(err)
		}

		return ai.StreamResponse(r, SalesCoach{}, q.Prompt)
	})
}

func main() {
	laravel.Run(laravel.Options{
		Packages: []laravel.Package{ai.New()},
		Routes:   laravel.Routes{Web: routes},
	})
}
