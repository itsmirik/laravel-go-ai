package ai

import (
	"regexp"
	"testing"
)

var uuid7Pattern = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`)

func TestNewIDIsAnIncreasingUUID7(t *testing.T) {
	previous := newID()
	for range 10000 {
		id := newID()
		if !uuid7Pattern.MatchString(id) {
			t.Fatalf("%q isn't a UUIDv7", id)
		}
		if id <= previous {
			t.Fatalf("%q doesn't sort after %q", id, previous)
		}
		previous = id
	}
}
