# Optional Linked Date Ranges Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development
> (if subagents available) or superpowers:executing-plans to implement this
> plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make cross-page date-range linking an off-by-default browser
preference while preserving each page's existing default range and the current
five-page linked behavior when enabled.

**Architecture:** Keep `YokedDatesStore` as the only sharing boundary. Version
its persisted state, enforce `disabled => range === null` during hydration, and
gate publishing and seeding in the store so the five page integrations remain
unchanged. Expose the preference through a small localized Settings component
that writes directly to the browser-local store.

**Tech Stack:** Svelte 5 runes, TypeScript, browser `localStorage`, Paraglide
JS, Vite Plus/Vitest, Testing Library-style DOM interaction.

______________________________________________________________________

## Required skills and constraints

- Use @superpowers:test-driven-development before implementation code.
- Use @testing-without-tautologies for every test change; assert observable
  state, persistence, requests, or rendered behavior rather than new
  source-text guards.
- Use @localization-paraglide before editing message catalogs or localized
  components.
- Use @kenn:commit before each commit and omit attribution blocks because this
  repository's `AGENTS.md` explicitly forbids them.
- Use @superpowers:verification-before-completion and
  @kenn:verify-before-handoff before claiming completion.
- Do not change page production components under `analytics/`, `usage/`,
  `activity/`, `trends/`, or `insights/`; the centralized store gate is the
  design boundary.
- Do not edit generated files under `frontend/src/lib/paraglide` by hand.

## File map

- `frontend/src/lib/stores/yokedDates.svelte.ts`: persisted preference schema,
  migration, disabled-state invariant, and sharing gates.
- `frontend/src/lib/stores/yokedDates.test.ts`: store migration, invariants,
  storage failure, enable/disable, and rolling-range tests.
- `frontend/src/lib/stores/sessions.test.ts`: explicitly enable linking in the
  existing tests that exercise clearing shared date state.
- `frontend/src/lib/components/analytics/AnalyticsPage.test.ts`: explicitly
  enable linking in existing runtime tests and verify Sessions adopts a shared
  seed.
- `frontend/src/lib/components/usage/UsagePage.test.ts`: verify Usage adopts a
  shared seed while linking is enabled.
- `frontend/src/lib/components/activity/ActivityPage.test.ts`: verify Activity
  adopts a representable shared seed while linking is enabled.
- `frontend/src/lib/components/trends/TrendsPage.test.ts`: isolate the singleton
  preference, retain enabled-link coverage, and add disabled deep-link
  coverage.
- `frontend/src/lib/components/insights/InsightsPage.test.ts`: verify Insights
  adopts a shared seed while linking is enabled.
- `frontend/src/lib/components/settings/DateRangeSettings.svelte`: localized
  browser-local checkbox UI.
- `frontend/src/lib/components/settings/DateRangeSettings.test.ts`: rendered
  checkbox behavior and persistence tests.
- `frontend/src/lib/components/settings/SettingsPage.svelte`: mount the new
  section with the other browser-local settings.
- `frontend/src/lib/components/settings/SettingsPage.test.ts`: verify the
  section remains available in read-only mode.
- `frontend/messages/{en,zh-CN,zh-TW,ko}.json`: synchronized localized copy.

### Task 1: Make the shared date store opt-in

**Files:**

- Modify: `frontend/src/lib/stores/yokedDates.test.ts`

- Modify: `frontend/src/lib/stores/yokedDates.svelte.ts`

- Modify: `frontend/src/lib/stores/sessions.test.ts`

- Modify: `frontend/src/lib/components/analytics/AnalyticsPage.test.ts`

- Modify: `frontend/src/lib/components/usage/UsagePage.test.ts`

- Modify: `frontend/src/lib/components/activity/ActivityPage.test.ts`

- Modify: `frontend/src/lib/components/trends/TrendsPage.test.ts`

- Modify: `frontend/src/lib/components/insights/InsightsPage.test.ts`

- [ ] **Step 1: Replace the old unconditional-store expectations with failing
  preference and migration tests**

In `yokedDates.test.ts`, retain the adapter tests and replace the current store
block with observable cases covering this matrix:

```ts
it("defaults to disabled with no shared range", () => {
  const store = new YokedDatesStore(fakeStorage());
  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
  expect(store.seedForPanel()).toBeNull();
});

it.each([
  {
    name: "valid range",
    range: {
      from: "2026-06-01",
      to: "2026-06-07",
      mode: "fixed",
      updatedAt: 123,
    },
  },
  { name: "malformed range", range: { from: "invalid" } },
])("migrates a version 1 $name to disabled empty state", ({ range }) => {
  const storage = fakeStorage({
    "yoked-dates": JSON.stringify({ version: 1, range }),
  });
  const store = new YokedDatesStore(storage);

  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
  expect(JSON.parse(storage.getItem("yoked-dates")!)).toEqual({
    version: 2,
    enabled: false,
    range: null,
  });
});

it("normalizes disabled version 2 state to a null range", () => {
  const storage = fakeStorage({
    "yoked-dates": JSON.stringify({
      version: 2,
      enabled: false,
      range: {
        from: "2026-06-01",
        to: "2026-06-07",
        mode: "fixed",
        updatedAt: 123,
      },
    }),
  });
  const store = new YokedDatesStore(storage);

  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
  expect(JSON.parse(storage.getItem("yoked-dates")!)).toEqual({
    version: 2,
    enabled: false,
    range: null,
  });
});

it("hydrates an enabled version 2 range", () => {
  const store = new YokedDatesStore(fakeStorage({
    "yoked-dates": JSON.stringify({
      version: 2,
      enabled: true,
      range: {
        from: "2026-06-01",
        to: "2026-06-07",
        mode: "rolling",
        windowDays: 7,
        updatedAt: 123,
      },
    }),
  }));

  expect(store.enabled).toBe(true);
  expect(store.range).toEqual({
    from: "2026-06-01",
    to: "2026-06-07",
    mode: "rolling",
    windowDays: 7,
    updatedAt: 123,
  });
});

it.each([
  "not json",
  JSON.stringify({ version: 99, enabled: true, range: null }),
  JSON.stringify({ version: 2, enabled: true, range: { from: "bad" } }),
])("fails malformed or unsupported state toward disabled", (raw) => {
  const store = new YokedDatesStore(fakeStorage({ "yoked-dates": raw }));
  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
});

it("ignores panel updates while disabled", () => {
  const storage = fakeStorage();
  const store = new YokedDatesStore(storage, () => 123);
  store.updateFromPanel({ from: "2026-06-01", to: "2026-06-07" });

  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
  expect(store.seedForPanel()).toBeNull();
  expect(storage.getItem("yoked-dates")).toBeNull();
});

it("publishes and seeds ranges while enabled", () => {
  const storage = fakeStorage();
  const store = new YokedDatesStore(storage, () => 123);
  store.setEnabled(true);
  store.updateFromPanel({
    from: "2026-05-21",
    to: "2026-06-19",
    mode: "rolling",
    windowDays: 30,
  });

  expect(store.seedForPanel()).toEqual({
    from: "2026-05-21",
    to: "2026-06-19",
    mode: "rolling",
    windowDays: 30,
    updatedAt: 123,
  });
  expect(JSON.parse(storage.getItem("yoked-dates")!)).toEqual({
    version: 2,
    enabled: true,
    range: expect.objectContaining({ windowDays: 30 }),
  });
});

it("disabling clears the shared range atomically", () => {
  const storage = fakeStorage();
  const store = new YokedDatesStore(storage, () => 123);
  store.setEnabled(true);
  store.updateFromPanel({ from: "2026-06-01", to: "2026-06-07" });
  store.setEnabled(false);

  expect(store.enabled).toBe(false);
  expect(store.range).toBeNull();
  expect(JSON.parse(storage.getItem("yoked-dates")!)).toEqual({
    version: 2,
    enabled: false,
    range: null,
  });
});

it("clear persists an empty range without changing the preference", () => {
  const storage = fakeStorage();
  const store = new YokedDatesStore(storage, () => 123);
  store.setEnabled(true);
  store.updateFromPanel({ from: "2026-06-01", to: "2026-06-07" });
  store.clear();

  expect(store.enabled).toBe(true);
  expect(store.range).toBeNull();
  expect(JSON.parse(storage.getItem("yoked-dates")!)).toEqual({
    version: 2,
    enabled: true,
    range: null,
  });
});
```

Also add cases where `getItem` throws and where `setItem` throws. Both must
leave the store usable without throwing; a read failure must produce
`enabled === false` and `range === null`, while a write failure may retain the
new in-memory state for the current tab.

- [ ] **Step 2: Run the store test and confirm the new API is missing**

Run from `frontend/`:

```bash
npm test -- src/lib/stores/yokedDates.test.ts
```

Expected: FAIL because `enabled` and `setEnabled` do not exist and version 1
currently hydrates as an active range.

- [ ] **Step 3: Implement the version 2 schema and disabled-state invariant**

In `yokedDates.svelte.ts`, change the stored shape and parser along these lines:

```ts
export interface StoredYokedDates {
  version: 2;
  enabled: boolean;
  range: YokedDateRange | null;
}

interface ParsedStoredYokedDates {
  state: StoredYokedDates;
  needsRewrite: boolean;
}

const STORAGE_VERSION = 2;

function disabledStoredState(): StoredYokedDates {
  return { version: STORAGE_VERSION, enabled: false, range: null };
}

function parseStored(value: unknown): ParsedStoredYokedDates | null {
  if (typeof value !== "object" || value === null) return null;
  const stored = value as {
    version?: unknown;
    enabled?: unknown;
    range?: unknown;
  };

  if (stored.version === 1) {
    return { state: disabledStoredState(), needsRewrite: true };
  }
  if (stored.version !== STORAGE_VERSION ||
      typeof stored.enabled !== "boolean") {
    return null;
  }
  if (!stored.enabled) {
    return {
      state: disabledStoredState(),
      needsRewrite: stored.range !== null,
    };
  }
  if (stored.range === null) {
    return {
      state: { version: STORAGE_VERSION, enabled: true, range: null },
      needsRewrite: false,
    };
  }
  const range = parseStoredRange(stored.range);
  if (!range) return null;
  return {
    state: { version: STORAGE_VERSION, enabled: true, range },
    needsRewrite: false,
  };
}
```

Add reactive `enabled`, reset before hydration, and central gates:

```ts
export class YokedDatesStore {
  enabled: boolean = $state(false);
  range: YokedDateRange | null = $state(null);

  private resetDisabled(): void {
    this.enabled = false;
    this.range = null;
  }

  hydrate(): void {
    this.resetDisabled();
    if (!this.storage) return;
    try {
      const raw = this.storage.getItem(YOKED_DATES_STORAGE_KEY);
      if (!raw) return;
      const parsed = parseStored(JSON.parse(raw));
      if (!parsed) return;
      this.enabled = parsed.state.enabled;
      this.range = parsed.state.range
        ? copyRange(parsed.state.range)
        : null;
      if (parsed.needsRewrite) this.persist();
    } catch {
      this.resetDisabled();
    }
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) this.range = null;
    this.persist();
  }

  updateFromPanel(current: PanelDateState): void {
    if (!this.enabled) return;
    // Existing validation, assignment, and persistence follow.
  }

  seedForPanel(): YokedDateRange | null {
    if (!this.enabled || !this.range) return null;
    return copyRange(this.range);
  }
}
```

Update `persist()` to write `{ version: 2, enabled: this.enabled, range }`. Keep
`clear()` ungated so session filter clears can remove shared state regardless of
the current preference.

- [ ] **Step 4: Run the store test and confirm it passes**

Run:

```bash
npm test -- src/lib/stores/yokedDates.test.ts
```

Expected: PASS, including migrations, normalization, storage errors, and rolling
intent.

- [ ] **Step 5: Update existing runtime test setup to make linking intent
  explicit**

In all affected singleton tests, reset with `yokedDates.setEnabled(false)`
instead of assigning `range` directly. Call `setEnabled(true)` only in tests
that expect a range to publish or seed:

- `sessions.test.ts`: the three `clearSessionFilters` yoke tests.
- `AnalyticsPage.test.ts`: the runtime test that seeds a rolling range before
  clearing session date params.
- `TrendsPage.test.ts`: the saved-yoke seed test and runtime tests that assert
  an explicit URL or refresh updates `yokedDates.range`.

Add an observable Trends integration case for the new default:

```ts
it("does not publish explicit URL dates while linking is disabled", async () => {
  window.history.replaceState(
    null,
    "",
    "/trends?window_days=30&from=2026-01-01&to=2026-01-31",
  );
  component = mount(TrendsPage, { target: document.body });
  await flushPromises();

  expect(mocks.getApiV1TrendsTerms).toHaveBeenCalled();
  expect(yokedDates.enabled).toBe(false);
  expect(yokedDates.range).toBeNull();
});
```

Keep the existing default tests in `analytics.test.ts`, `usage.test.ts`, and
`activity.test.ts`: they already assert rolling 365 days, rolling 30 days, and
the day preset respectively. Do not duplicate those assertions in source-text
tests.

- [ ] **Step 6: Add observable enabled-seeding coverage for all five pages**

Add one runtime test per page that enables the store, publishes a representable
fixed or rolling range, mounts a bare route, and asserts the page's own date
state adopts the shared seed:

- `AnalyticsPage.test.ts` (Sessions): reset Analytics to its 365-day state,
  publish a rolling 30-day seed, mount `/sessions`, and assert
  `analytics.windowDays`, `from`, and `to` match the seed.
- `UsagePage.test.ts`: reset Usage to its rolling 30-day state, publish a fixed
  seven-day seed, mount `/usage` with `usage.fetchAll` mocked, and assert
  `usage.isPinned`, `from`, and `to` match the seed.
- `ActivityPage.test.ts`: add a rendered-component describe block that stubs
  `ResizeObserver`, `activity.attach`, `activity.loadFilterOptions`, and
  `activity.load`; publish a fixed seven-day seed, mount `/activity`, and
  assert `activity.preset === "custom"`, `from`, and `to` match it.
- `TrendsPage.test.ts`: retain the existing observable saved-yoke seed test,
  with `setEnabled(true)` added to its setup.
- `InsightsPage.test.ts`: import the real `analytics`, `router`, and
  `yokedDates` singletons alongside the existing component mocks; publish a
  fixed seven-day seed, mount bare `/insights`, and assert
  `analytics.isPinned`, `from`, and `to` match it. Mock
  `analytics.fetchSignalsForInsights` so the test performs no API work.

Each describe block must disable and clear the singleton during cleanup. Assert
page state or requests, not whether source text contains a store method name.

- [ ] **Step 7: Run the affected store and page tests**

Run:

```bash
npm test -- \
  src/lib/stores/yokedDates.test.ts \
  src/lib/stores/sessions.test.ts \
  src/lib/components/analytics/AnalyticsPage.test.ts \
  src/lib/components/usage/UsagePage.test.ts \
  src/lib/components/activity/ActivityPage.test.ts \
  src/lib/components/trends/TrendsPage.test.ts \
  src/lib/components/insights/InsightsPage.test.ts
```

Expected: PASS. Every date-aware page observably adopts an enabled shared seed,
and the store tests prove disabled publishing and seeding are inert at the
single sharing boundary.

- [ ] **Step 8: Commit the opt-in store behavior**

After invoking @kenn:commit:

```bash
git add \
  frontend/src/lib/stores/yokedDates.svelte.ts \
  frontend/src/lib/stores/yokedDates.test.ts \
  frontend/src/lib/stores/sessions.test.ts \
  frontend/src/lib/components/analytics/AnalyticsPage.test.ts \
  frontend/src/lib/components/usage/UsagePage.test.ts \
  frontend/src/lib/components/activity/ActivityPage.test.ts \
  frontend/src/lib/components/trends/TrendsPage.test.ts \
  frontend/src/lib/components/insights/InsightsPage.test.ts
git commit -m "feat(frontend): make date linking opt-in"
```

Use a rationale-first body explaining that a Sessions one-year selection should
not silently expand costlier pages and that migration deliberately fails toward
disabled. Do not add attribution text.

### Task 2: Add the localized Settings preference

**Files:**

- Create: `frontend/src/lib/components/settings/DateRangeSettings.svelte`

- Create: `frontend/src/lib/components/settings/DateRangeSettings.test.ts`

- Modify: `frontend/src/lib/components/settings/SettingsPage.svelte`

- Modify: `frontend/src/lib/components/settings/SettingsPage.test.ts`

- Modify: `frontend/messages/en.json`

- Modify: `frontend/messages/zh-CN.json`

- Modify: `frontend/messages/zh-TW.json`

- Modify: `frontend/messages/ko.json`

- [ ] **Step 1: Add failing rendered-component tests for the preference**

Create `DateRangeSettings.test.ts` with jsdom tests that mount the component and
interact with the actual checkbox:

```ts
// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from "vite-plus/test";
import { mount, tick, unmount } from "svelte";
import { yokedDates } from "../../stores/yokedDates.svelte.js";
// @ts-ignore
import DateRangeSettings from "./DateRangeSettings.svelte";

let component: ReturnType<typeof mount> | undefined;

beforeEach(() => {
  localStorage.clear();
  yokedDates.setEnabled(false);
});

afterEach(() => {
  if (component) unmount(component);
  component = undefined;
  yokedDates.setEnabled(false);
  localStorage.clear();
  document.body.innerHTML = "";
});

describe("DateRangeSettings", () => {
  it("enables linked date ranges from an unchecked default", async () => {
    component = mount(DateRangeSettings, { target: document.body });
    const label = Array.from(document.querySelectorAll("label")).find(
      (candidate) =>
        candidate.textContent?.includes("Link date ranges across pages"),
    );
    const checkbox = label?.querySelector<HTMLInputElement>(
      'input[type="checkbox"]',
    ) ?? null;

    expect(checkbox).not.toBeNull();
    expect(checkbox!.checked).toBe(false);
    expect(document.body.textContent).toContain("Link date ranges across pages");

    checkbox!.click();
    await tick();

    expect(yokedDates.enabled).toBe(true);
    expect(JSON.parse(localStorage.getItem("yoked-dates")!)).toEqual({
      version: 2,
      enabled: true,
      range: null,
    });
  });

  it("disabling the checkbox clears the shared range", async () => {
    yokedDates.setEnabled(true);
    yokedDates.updateFromPanel({
      from: "2026-06-01",
      to: "2026-06-07",
    });
    component = mount(DateRangeSettings, { target: document.body });
    const label = Array.from(document.querySelectorAll("label")).find(
      (candidate) =>
        candidate.textContent?.includes("Link date ranges across pages"),
    );
    const checkbox = label!.querySelector<HTMLInputElement>(
      'input[type="checkbox"]',
    )!;

    checkbox.click();
    await tick();

    expect(yokedDates.enabled).toBe(false);
    expect(yokedDates.range).toBeNull();
  });
});
```

Add a `SettingsPage.test.ts` case that resolves backend settings with
`read_only: true`, mounts the page, and asserts the Date ranges heading and
localized checkbox label are present. Assert `getApiV1SettingsWorktreeMappings`
is not called; `WorktreeMappingSettings` still mounts and renders its existing
read-only message. This tests the spec's read-only requirement without changing
existing worktree behavior or inspecting source text.

- [ ] **Step 2: Run the new component tests and confirm the component is
  missing**

Run:

```bash
npm test -- \
  src/lib/components/settings/DateRangeSettings.test.ts \
  src/lib/components/settings/SettingsPage.test.ts
```

Expected: FAIL because `DateRangeSettings.svelte` and its message functions do
not exist.

- [ ] **Step 3: Add synchronized localized message keys**

Add these three keys to every catalog, near the existing settings keys:

| Key                                | `en`                                                                          | `zh-CN`                                              | `zh-TW`                                              | `ko`                                                                           |
| ---------------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------ |
| `settings_date_ranges_title`       | Date ranges                                                                   | 日期范围                                             | 日期範圍                                             | 날짜 범위                                                                      |
| `settings_date_ranges_description` | Share date selections across Sessions, Usage, Activity, Trends, and Insights. | 在会话、用量、活动、趋势和洞察页面之间共享日期选择。 | 在會話、用量、活動、趨勢和洞察頁面之間共享日期選擇。 | 세션, 사용량, 활동, 트렌드, 인사이트 페이지에서 선택한 날짜 범위를 공유합니다. |
| `settings_date_ranges_link`        | Link date ranges across pages                                                 | 跨页面关联日期范围                                   | 跨頁面連結日期範圍                                   | 페이지 간 날짜 범위 연결                                                       |

Run:

```bash
npm run i18n:compile
```

Expected: PASS with identical catalog key sets and generated message typings
available to the Svelte compiler.

- [ ] **Step 4: Implement the Settings component and mount it**

Create `DateRangeSettings.svelte`:

```svelte
<script lang="ts">
  import { m } from "../../i18n/index.js";
  import { yokedDates } from "../../stores/yokedDates.svelte.js";
  import SettingsSection from "./SettingsSection.svelte";

  function handleChange(event: Event) {
    yokedDates.setEnabled(
      (event.currentTarget as HTMLInputElement).checked,
    );
  }
</script>

<SettingsSection
  title={m.settings_date_ranges_title()}
  description={m.settings_date_ranges_description()}
>
  <label class="date-range-toggle">
    <input
      type="checkbox"
      checked={yokedDates.enabled}
      onchange={handleChange}
    />
    <span>{m.settings_date_ranges_link()}</span>
  </label>
</SettingsSection>

<style>
  .date-range-toggle {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-secondary);
    cursor: pointer;
  }

  .date-range-toggle input {
    accent-color: var(--accent-blue);
  }
</style>
```

Import it in `SettingsPage.svelte` and render `<DateRangeSettings />` after
`<AppearanceSettings />`, keeping the browser-local preferences together. Do not
add an API field or save button.

- [ ] **Step 5: Run Settings tests, type checks, and the design conformance
  check**

Run:

```bash
npm test -- \
  src/lib/components/settings/DateRangeSettings.test.ts \
  src/lib/components/settings/SettingsPage.test.ts
npm run check
npm run check:kit-ui
```

Expected: PASS. The checkbox is rendered, toggles persisted store state, clears
the range when disabled, and remains present in read-only mode.

- [ ] **Step 6: Commit the localized preference UI**

After invoking @kenn:commit:

```bash
git add \
  frontend/src/lib/components/settings/DateRangeSettings.svelte \
  frontend/src/lib/components/settings/DateRangeSettings.test.ts \
  frontend/src/lib/components/settings/SettingsPage.svelte \
  frontend/src/lib/components/settings/SettingsPage.test.ts \
  frontend/messages/en.json \
  frontend/messages/zh-CN.json \
  frontend/messages/zh-TW.json \
  frontend/messages/ko.json
git commit -m "feat(settings): add linked date preference"
```

Use a body explaining that linking remains useful but should require an explicit
browser-local choice because page query costs differ. Do not commit generated
Paraglide files or add attribution text.

### Task 3: Verify page defaults and full frontend behavior

**Files:**

- No planned file changes.

- [ ] **Step 1: Recompile localization and run focused behavior tests**

Run from `frontend/`:

```bash
npm run i18n:compile
npm test -- \
  src/lib/stores/yokedDates.test.ts \
  src/lib/stores/sessions.test.ts \
  src/lib/stores/analytics.test.ts \
  src/lib/stores/usage.test.ts \
  src/lib/stores/activity.test.ts \
  src/lib/components/analytics/AnalyticsPage.test.ts \
  src/lib/components/usage/UsagePage.test.ts \
  src/lib/components/activity/ActivityPage.test.ts \
  src/lib/components/trends/TrendsPage.test.ts \
  src/lib/components/insights/InsightsPage.test.ts \
  src/lib/components/settings/DateRangeSettings.test.ts \
  src/lib/components/settings/SettingsPage.test.ts
```

Expected: PASS. In particular, existing store tests still prove Sessions = 365
days, Usage = 30 days, and Activity = day when no shared seed is available.

- [ ] **Step 2: Run the complete frontend validation suite**

Run:

```bash
npm run check
npm run check:kit-ui
npm test
```

Expected: all commands PASS with no catalog mismatch, Svelte/TypeScript errors,
design-control violations, or frontend test failures.

- [ ] **Step 3: Inspect the final repository state**

From the repository root, run:

```bash
git status --short
git log -5 --oneline
```

Expected: the worktree is clean. Do not create an empty verification commit.
