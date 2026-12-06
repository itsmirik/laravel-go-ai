package ai

import (
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"sync"
	"time"
)

// maxCounter is the largest value of the 12-bit counter in a UUIDv7's
// rand_a field.
const maxCounter = 1<<12 - 1

// idClock hands out increasing UUIDv7 timestamps and counters.
var idClock struct {
	sync.Mutex
	millis  int64
	counter uint16
}

// newID returns a UUIDv7 that sorts after every one returned before it,
// even within one millisecond, using a 12-bit counter as RFC 9562 method 1
// describes. Stored messages are ordered by their ids, as laravel/ai orders
// them, so a reply must never sort before its prompt.
func newID() string {
	millis, counter := nextTick()
	var b [16]byte
	binary.BigEndian.PutUint64(b[0:8], uint64(millis)<<16)
	b[6] = 0x70 | byte(counter>>8)
	b[7] = byte(counter)
	if _, err := rand.Read(b[8:]); err != nil {
		panic("ai: reading random bytes: " + err.Error())
	}
	b[8] = 0x80 | b[8]&0x3f

	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func nextTick() (int64, uint16) {
	idClock.Lock()
	defer idClock.Unlock()
	now := time.Now().UnixMilli()
	switch {
	case now > idClock.millis:
		idClock.millis, idClock.counter = now, 0
	case idClock.counter < maxCounter:
		idClock.counter++
	default:
		idClock.millis, idClock.counter = idClock.millis+1, 0
	}

	return idClock.millis, idClock.counter
}
