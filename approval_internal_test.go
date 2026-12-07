package ai

import (
	"strings"
	"testing"
)

func TestDecisionsValidate(t *testing.T) {
	pending := []PendingApproval{{ID: "a"}, {ID: "b"}}
	cases := map[string]struct {
		decisions Decisions
		wantErr   string
	}{
		"all decided":      {Decisions{"a": Approve(), "b": Reject("")}, ""},
		"wildcard":         {Decisions{"a": Approve(), "*": Reject("no")}, ""},
		"missing one":      {Decisions{"a": Approve()}, "don't match"},
		"unknown id":       {Decisions{"a": Approve(), "b": Approve(), "c": Approve()}, "don't match"},
		"wildcard edit":    {Decisions{"*": Edit(map[string]int{"x": 1})}, "can't edit"},
		"unencodable edit": {Decisions{"a": Edit(func() {}), "b": Approve()}, "can't be encoded"},
	}
	for name, c := range cases {
		err := c.decisions.validate(pending)
		if c.wantErr == "" && err != nil || c.wantErr != "" && (err == nil || !strings.Contains(err.Error(), c.wantErr)) {
			t.Errorf("%s: err = %v, want %q", name, err, c.wantErr)
		}
	}
}

func TestApprovalMismatchErrorNamesThePendingCalls(t *testing.T) {
	err := &ApprovalMismatchError{Pending: []PendingApproval{{ID: "toolu_1"}, {ID: "toolu_2"}}}

	if !strings.HasSuffix(err.Error(), "toolu_1, toolu_2") {
		t.Fatalf("Error() = %q", err.Error())
	}
}
