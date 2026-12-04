// Package ai is a port of laravel/ai, the Laravel AI SDK, to Laravel for Go.
// It prompts agents with tools, structured output, streaming, and failover
// across Anthropic, OpenAI, Gemini, and OpenAI-compatible providers, makes
// embeddings, and fakes all of it in tests.
//
// Install it in bootstrap/app.go:
//
//	laravel.Options{Packages: []laravel.Package{ai.New()}}
//
// Then prompt any type with an Instructions method:
//
//	type SalesCoach struct{}
//
//	func (SalesCoach) Instructions() string { return "You are a sales coach." }
//
//	response, err := ai.Prompt(ctx, SalesCoach{}, "Analyze this transcript...")
package ai
