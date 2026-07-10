import { rollingRange } from "../utils/dates.js";
import type { PanelDateState } from "./yokedDates.svelte.js";

export type AnalyticsDatePage = "sessions" | "insights";

const DEFAULT_WINDOW_DAYS = 365;

// Sessions and Insights share analytics results and filters, but an opted-out
// date selection must survive navigation without becoming the other page's
// selection. Rolling ranges are rematerialized so retained presets stay fresh.
class AnalyticsPageDatesStore {
  #retained: Partial<Record<AnalyticsDatePage, PanelDateState>> = {};

  retain(page: AnalyticsDatePage, state: PanelDateState): void {
    this.#retained[page] = { ...state };
  }

  restore(page: AnalyticsDatePage): PanelDateState {
    const retained = this.#retained[page];
    if (retained?.mode === "fixed") return { ...retained };

    const windowDays = retained?.windowDays ?? DEFAULT_WINDOW_DAYS;
    const range = rollingRange(windowDays);
    return {
      from: range.from,
      to: range.to,
      mode: "rolling",
      windowDays,
    };
  }

  clear(): void {
    this.#retained = {};
  }
}

export const analyticsPageDates = new AnalyticsPageDatesStore();
