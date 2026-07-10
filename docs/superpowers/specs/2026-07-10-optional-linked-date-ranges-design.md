# Optional Linked Date Ranges Design

**Status:** Approved

## Context

agentsview currently persists one date range and applies it unconditionally
across Sessions, Usage, Activity, Trends, and Insights. The pages have different
query costs and useful defaults: Sessions can efficiently show a year, while
Usage and Activity become substantially more expensive over that span. Visiting
one page after selecting a range on another can therefore trigger an
unexpectedly expensive query.

Sessions already has the desired rolling 365-day default. Usage defaults to a
rolling 30-day window, and Activity defaults to the current day. The shared
date-range state overrides those page-appropriate defaults on bare routes.

## Goals

- Make cross-page date linking opt-in and disabled by default.
- Preserve the existing linked behavior across all five date-aware pages when
  the user enables it.
- Let Sessions use its rolling 365-day default when linking is disabled.
- Preserve the existing independent defaults for Usage, Activity, Trends, and
  Insights.
- Apply the disabled default immediately to existing installations.
- Keep explicit date parameters in a page URL authoritative for that page.

## Non-goals

- Changing backend date-range limits or query implementations.
- Changing the independent defaults of Usage, Activity, Trends, or Insights.
- Synchronizing this browser preference through the server or across devices.
- Adding real-time synchronization between multiple open browser tabs.
- Redesigning the date picker or other page filters.

## Design

### Preference and persistence

The existing `YokedDatesStore` remains the single boundary for cross-page date
sharing. Its persisted schema gains an `enabled` boolean and advances to a new
storage version. The store exposes the enabled state and a method for changing
it.

New stores initialize with linking disabled and no shared range. The store
maintains the invariant `enabled === false` implies `range === null`. Parsing
and hydration normalize a new-version payload with a disabled preference and a
non-null range to the disabled, empty state so direct readers of `range` agree
with the gated sharing methods.

Any parseable object with the version 1 marker migrates to the disabled, empty
state, regardless of whether its legacy range is valid. This ensures the
performance fix takes effect immediately after an upgrade and prevents malformed
legacy state from being rejected again on every reload. Hydration rewrites the
migrated state to the new schema immediately when storage is writable.

Disabling linking clears the stored shared range. Re-enabling linking therefore
does not revive an old fixed range. Enabling the preference alone does not pick
a page default: the next explicit date selection or explicit date URL
establishes the shared range.

As today, unavailable, malformed, or full `localStorage` must not break the UI.
The store falls back to in-memory state, with linking disabled when persisted
state cannot be read.

Persistence remains last-writer-wins between browser tabs. The store does not
listen for `storage` events, so another already-open tab may retain stale
in-memory preference state and overwrite a newer value on its next persisted
date change. This is the existing cross-tab behavior for shared ranges and is
not expanded in this change.

### Store behavior

The store gates its existing public sharing operations:

- `updateFromPanel` does nothing while linking is disabled.
- `seedForPanel` returns no range while linking is disabled.
- `clear` clears any shared range when called.
- Disabling through the new setter clears and persists the range atomically.

Keeping the gate in the store means the existing page integrations do not need
separate preference checks. Sessions, Usage, Activity, Trends, and Insights can
continue publishing and requesting shared ranges through the same API, while
disabled behavior is consistent across every caller.

Page-local behavior remains unchanged. A date selection still updates the
current page, its URL, and its own requests. An explicit dated URL still wins
over local page defaults. When linking is enabled, that explicit date also
updates the shared range for later navigation to another bare date-aware route.

Activity retains its existing representability check: it does not adopt a shared
range wider than its backend can express.

### Settings UI

Add a browser-local **Date ranges** section to the Settings page. It contains a
single checkbox labeled **Link date ranges across pages** with supporting copy
that names Sessions, Usage, Activity, Trends, and Insights and explains that a
selection on one will apply to the others.

The checkbox reflects `YokedDatesStore.enabled` and applies changes immediately.
It does not call the backend settings API and remains meaningful in read-only
mode. The section follows the existing `SettingsSection` and checkbox patterns
without adding a new shared control.

All user-visible copy is added to every locale catalog listed by the Paraglide
configuration, keeping locale key sets identical.

## Data flow

With linking disabled:

1. A bare page uses its own default or retained page-local state.
1. The user changes that page's date picker.
1. The page updates its own state, URL, and request.
1. The attempted shared-store update is ignored.
1. Another bare page continues to use its own default.

With linking enabled:

1. The user selects a date range or opens an explicit dated URL.
1. The current page updates itself and publishes the normalized range.
1. The shared store persists that range.
1. A later bare date-aware page requests a seed and adopts the shared range.
1. Page-specific URL precedence and Activity's maximum-span protection remain
   unchanged.

## Testing

Store tests will verify:

- disabled and empty defaults;
- unconditional migration of parseable version 1 payloads to disabled and empty
  state, including malformed legacy ranges;
- hydration of valid new-version state;
- normalization of disabled new-version state with a non-null range;
- rejection of malformed or unsupported state;
- safe fallback when storage reads or writes throw;
- ignored updates and empty seeds while disabled;
- enabling, publishing, seeding, disabling, and clearing persistence;
- preservation of rolling-window intent while enabled.

Component and integration tests will verify:

- the localized Settings checkbox reflects and changes the preference;
- Sessions retains its rolling 365-day default without a shared range;
- Usage retains its rolling 30-day default without a shared range;
- Activity retains its current-day default without a shared range;
- enabled linking continues to seed all five date-aware pages;
- explicit dated URLs update the shared range only when linking is enabled.

After catalog or component changes, run `npm run i18n:compile` and
`npm run check` from `frontend/`, plus the focused frontend test suites.

## Acceptance criteria

- Upgrading or opening a fresh installation leaves cross-page date linking off.
- Opening Sessions on a bare route uses a rolling 365-day range without causing
  Usage or Activity to inherit it.
- Opening Usage and Activity on bare routes uses their existing independent
  defaults.
- The Settings checkbox enables and disables linking without a server save.
- When enabled, all five existing date-aware pages retain the current shared
  date behavior.
- Disabling linking removes the saved shared range.
- Date deep links remain shareable and authoritative for their target page.
