package ai

import (
	"maps"
	"strings"

	"go.laravel.com/config"
)

// Config is the package's settings, the counterpart of laravel/ai's
// config/ai.php. Each provider reads the same environment variables as
// laravel/ai, such as ANTHROPIC_API_KEY and OPENAI_URL.
type Config struct {
	// Default is the provider agents use when neither the agent nor the
	// prompt names one. AI_DEFAULT_PROVIDER sets it; it is openai unless set.
	Default string
	// DefaultForEmbeddings is the provider embeddings use.
	// AI_DEFAULT_EMBEDDINGS_PROVIDER sets it; it is openai unless set.
	DefaultForEmbeddings string
	// Providers are the providers agents may use, by name.
	Providers map[string]Provider
}

// Provider is one provider's settings.
type Provider struct {
	// Driver is the API the provider speaks, such as anthropic, openai, or
	// openai-compatible.
	Driver string
	// Key is the API key.
	Key string
	// URL is the API's base URL, for a proxy or a self-hosted model.
	URL string
	// KeyEnv names the environment variable Key comes from, for error
	// messages.
	KeyEnv string
	// Models overrides the provider's default models.
	Models Models
	// Headers are sent with every request to the provider.
	Headers map[string]string
}

// Models are a provider's default models.
type Models struct {
	// Text is the model agents use when none is chosen.
	Text string
	// Cheapest and Smartest are the models [Options.UseCheapestModel] and
	// [Options.UseSmartestModel] choose.
	Cheapest, Smartest string
	// Embeddings is the model embeddings use, and Dimensions their size.
	Embeddings string
	Dimensions int
}

// driverDefaults are each driver's base URL and models, as laravel/ai ships
// them.
var driverDefaults = map[string]Provider{
	"anthropic": {URL: "https://api.anthropic.com/v1", Models: Models{
		Text: "claude-sonnet-5-5", Cheapest: "claude-haiku-5-5", Smartest: "claude-fable-5-2",
	}},
	"openai": {URL: "https://api.openai.com/v1", Models: Models{
		Text: "gpt-6.2-sol", Cheapest: "gpt-6-luna", Smartest: "gpt-6.2-astra",
		Embeddings: "text-embedding-3-small", Dimensions: 1536,
	}},
	"gemini": {URL: "https://generativelanguage.googleapis.com/v1beta", Models: Models{
		Text: "gemini-4-hydrogen", Cheapest: "gemini-3.1-flash-lite", Smartest: "gemini-4-carbon",
		Embeddings: "gemini-embedding-2", Dimensions: 3072,
	}},
	"deepseek": {URL: "https://api.deepseek.com/v1", Models: Models{
		Text: "deepseek-flash", Cheapest: "deepseek-flash", Smartest: "deepseek-v4-pro",
	}},
	"groq": {URL: "https://api.groq.com/openai/v1", Models: Models{
		Text: "openai/gpt-oss-120b", Cheapest: "openai/gpt-oss-20b", Smartest: "openai/gpt-oss-120b",
	}},
	"mistral": {URL: "https://api.mistral.ai/v1", Models: Models{
		Text: "mistral-large-4-0", Cheapest: "mistral-small-2603", Smartest: "mistral-large-4-0",
		// Mistral's embeddings take no dimensions: they are 1024 wide.
		Embeddings: "mistral-embed-2312",
	}},
	// Ollama is reached through its OpenAI-compatible API.
	"ollama": {URL: "http://localhost:11434/v1", Models: Models{
		Text: "qwen3.5:4b", Cheapest: "qwen3.5:0.8b", Smartest: "gemma4:cloud", Embeddings: "nomic-embed-text",
	}},
	"openrouter": {URL: "https://openrouter.ai/api/v1", Models: Models{
		Text: "anthropic/claude-sonnet-5.5", Cheapest: "anthropic/claude-haiku-5.5", Smartest: "anthropic/claude-fable-5.2",
		Embeddings: "google/gemini-embedding-001", Dimensions: 1536,
	}},
	"xai": {URL: "https://api.x.ai/v1", Models: Models{
		Text: "grok-4.7", Cheapest: "grok-4.20-non-reasoning", Smartest: "grok-4.7",
	}},
}

// providerEnv lists the providers configured out of the box: name, driver,
// and the prefix of their environment variables.
var providerEnv = []struct{ name, driver, prefix string }{
	{"anthropic", "anthropic", "ANTHROPIC"},
	{"openai", "openai", "OPENAI"},
	{"gemini", "gemini", "GEMINI"},
	{"deepseek", "openai-compatible", "DEEPSEEK"},
	{"groq", "openai-compatible", "GROQ"},
	{"mistral", "openai-compatible", "MISTRAL"},
	{"ollama", "openai-compatible", "OLLAMA"},
	{"openrouter", "openai-compatible", "OPENROUTER"},
	{"xai", "openai", "XAI"},
	{"openai-compatible", "openai-compatible", "OPENAI_COMPATIBLE"},
}

// configFrom reads the package's settings from env.
func configFrom(env *config.Env) Config {
	cfg := Config{
		Default:              env.String("AI_DEFAULT_PROVIDER", "openai"),
		DefaultForEmbeddings: env.String("AI_DEFAULT_EMBEDDINGS_PROVIDER", "openai"),
		Providers:            map[string]Provider{},
	}
	for _, p := range providerEnv {
		defaults := driverDefaults[p.name]
		cfg.Providers[p.name] = Provider{
			Driver: p.driver,
			Key:    env.String(p.prefix+"_API_KEY", ""),
			KeyEnv: p.prefix + "_API_KEY",
			URL:    strings.TrimSuffix(env.String(p.prefix+"_URL", defaults.URL), "/"),
			Models: defaults.Models,
		}
	}

	return cfg
}

// clone returns a copy of cfg that changes to the copy don't reach.
func (cfg Config) clone() Config {
	cfg.Providers = maps.Clone(cfg.Providers)

	return cfg
}
