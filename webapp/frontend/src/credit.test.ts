import { describe, expect, it } from "vitest";
import { remaining, usd } from "./credit";

const none = { limit: null, limit_remaining: null, usage: null, usage_daily: null, balance: null };

describe("the credit in the top bar", () => {
  it("is the account's balance when the key may read it", () => {
    expect(remaining({ ...none, balance: 3.75, limit_remaining: 1 })).toBe(3.75);
  });

  it("is the key's own limit otherwise, and unknown when neither is said", () => {
    expect(remaining({ ...none, limit_remaining: 1.5 })).toBe(1.5);
    expect(remaining(none)).toBeNull();
  });

  it("shows cents, and a tenth of a cent under a dollar", () => {
    expect(usd(12.345)).toBe("$12.35");
    expect(usd(0.0123)).toBe("$0.012");
  });
});
