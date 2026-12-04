package ai

import (
	"context"
	"errors"

	laravel "go.laravel.com"
)

// errNotInstalled is returned when the context's application doesn't have the
// package.
var errNotInstalled = errors.New("ai: add ai.New() to laravel.Options.Packages in bootstrap/app.go")

// Package installs the AI SDK in an application. List it in
// laravel.Options.Packages:
//
//	Packages: []laravel.Package{ai.New()}
type Package struct {
	changes []func(cfg *Config)
}

// New returns the AI package, configured from the environment.
func New() *Package {
	return &Package{}
}

// Configure returns a copy of the package that applies change to its
// settings after reading them from the environment, such as to add a
// provider or change a default model.
func (p *Package) Configure(change func(cfg *Config)) *Package {
	changes := append(append([]func(cfg *Config){}, p.changes...), change)

	return &Package{changes: changes}
}

// state is what the package keeps for one application.
type state struct {
	config Config
	fakes  *fakes
}

// Register reads the package's settings and makes them available to agents.
func (p *Package) Register(app *laravel.Registrar) error {
	cfg := configFrom(app.Env())
	for _, change := range p.changes {
		change(&cfg)
	}
	app.Services(&state{config: cfg.clone(), fakes: newFakes()})

	return nil
}

// stateOf returns the package's state for ctx's application.
func stateOf(ctx context.Context) (s *state, err error) {
	defer func() {
		if recover() != nil {
			s, err = nil, errNotInstalled
		}
	}()

	return laravel.ServicesOf[*state](ctx), nil
}
