import { env } from "cloudflare:test";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GatewayError } from "../src/errors";
import {
  checkAndIncrementRateLimit,
  estimateInputTokens,
  estimateRequestCostUsd,
  recordActualTokens,
  recordShadowCost,
} from "../src/ratelimit";
import type { AuthContext } from "../src/types";

function makeAuth(overrides: Partial<AuthContext> = {}): AuthContext {
  return {
    tenantId: "ten_rl_default",
    tenantPlan: "free",
    privacyMode: "standard",
    dailyBudgetUsd: 0,
    apiKeyId: "key_rl_default",
    scopes: ["chat", "embed", "mcp"],
    allowedRoutes: ["auto:fastest", "auto:smart", "auto:quota", "auto:distilled"],
    rpmLimit: 20,
    rpdLimit: 500,
    tpmLimit: 40000,
    isInternal: false,
    ...overrides,
  };
}

describe("Task 3: Atomic D1 Rate Limiting (rpm, rpd, tpm, daily_budget_usd)", () => {
  it("1. concurrent burst of 12 calls with rpmLimit=5 allows exactly 5 and rejects 7 with 429", async () => {
    const auth = makeAuth({
      apiKeyId: "key_burst_1",
      tenantId: "ten_burst_1",
      rpmLimit: 5,
      rpdLimit: 100,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    const nowSec = 1796307338; // % 60 === 38 -> retryAfterSec = 22

    const outcomes = await Promise.allSettled(
      Array.from({ length: 12 }, () =>
        checkAndIncrementRateLimit(env.DB, auth, 100, nowSec),
      ),
    );

    const fulfilled = outcomes.filter((o) => o.status === "fulfilled");
    const rejected = outcomes.filter(
      (o): o is PromiseRejectedResult => o.status === "rejected",
    );

    expect(fulfilled).toHaveLength(5);
    expect(rejected).toHaveLength(7);

    for (const item of rejected) {
      expect(item.reason).toBeInstanceOf(GatewayError);
      const err = item.reason as GatewayError;
      expect(err.status).toBe(429);
      expect(err.code).toBe("rate_limit_exceeded");
      expect(err.retryAfterSec).toBeGreaterThanOrEqual(1);
      expect(err.retryAfterSec).toBeLessThanOrEqual(60);
      expect(err.retryAfterSec).toBe(22);
    }

    // Verify 12-way RPM burst (rpmLimit=5) does not increment RPD beyond 5
    const rpdAfterBurst = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_burst_1:20261203")
      .first<{ count: number }>();
    expect(rpdAfterBurst?.count).toBe(5);

    // Verify minute boundary Retry-After is bounded to 1..60 (60 at :00, 1 at :59)
    const boundaryAuth = makeAuth({
      apiKeyId: "key_burst_boundary",
      rpmLimit: 0,
      rpdLimit: 100,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    await expect(
      checkAndIncrementRateLimit(env.DB, boundaryAuth, 10, 1796307300),
    ).rejects.toMatchObject({ status: 429, retryAfterSec: 60 });
    await expect(
      checkAndIncrementRateLimit(env.DB, boundaryAuth, 10, 1796307359),
    ).rejects.toMatchObject({ status: 429, retryAfterSec: 1 });
  });

  it("2. enforces rpdLimit and resets cleanly across UTC midnight boundary", async () => {
    const auth = makeAuth({
      apiKeyId: "key_rpd_boundary",
      tenantId: "ten_rpd_boundary",
      rpmLimit: 100,
      rpdLimit: 3,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });

    // 2026-12-03T23:59:50Z (10 seconds before 2026-12-04T00:00:00Z)
    const beforeMidnight = Math.floor(Date.parse("2026-12-03T23:59:50Z") / 1000);
    await checkAndIncrementRateLimit(env.DB, auth, 10, beforeMidnight);
    await checkAndIncrementRateLimit(env.DB, auth, 10, beforeMidnight);
    await checkAndIncrementRateLimit(env.DB, auth, 10, beforeMidnight);

    try {
      await checkAndIncrementRateLimit(env.DB, auth, 10, beforeMidnight);
      expect.unreachable("Expected 4th request to reject with 429");
    } catch (err) {
      expect(err).toBeInstanceOf(GatewayError);
      const gwErr = err as GatewayError;
      expect(gwErr.status).toBe(429);
      expect(gwErr.code).toBe("rate_limit_exceeded");
      expect(gwErr.retryAfterSec).toBe(10);
    }

    const oldDayRow = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_rpd_boundary:20261203")
      .first<{ count: number }>();
    expect(oldDayRow?.count).toBe(3);

    // Cross UTC midnight to 2026-12-04T00:00:00Z -> fresh RPD window
    const atMidnight = beforeMidnight + 10;
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 10, atMidnight),
    ).resolves.toBeUndefined();

    const newDayRow = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_rpd_boundary:20261204")
      .first<{ count: number }>();
    expect(newDayRow?.count).toBe(1);
  });

  it("3. pre-checks tpmLimit with estTokens and atomically accumulates recordActualTokens", async () => {
    const auth = makeAuth({
      apiKeyId: "key_tpm_1",
      tenantId: "ten_tpm_1",
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 1000,
      dailyBudgetUsd: 0,
    });
    const nowSec = 1796307420; // exact minute start -> retryAfterSec = 60

    // Initial check with estTokens=400 passes (0 + 400 <= 1000)
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 400, nowSec),
    ).resolves.toBeUndefined();

    // Record actual tokens in two steps to verify atomic accumulation (700 + 150 = 850)
    await recordActualTokens(env.DB, auth, 700, 0.001, nowSec);
    await recordActualTokens(env.DB, auth, 150, 0.0005, nowSec);

    const tpmRow = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'tpm'",
    )
      .bind(`tpm:key_tpm_1:${Math.floor(nowSec / 60)}`)
      .first<{ count: number }>();
    expect(tpmRow?.count).toBe(850);

    // Pre-check 850 + 200 > 1000 -> rejects 429
    try {
      await checkAndIncrementRateLimit(env.DB, auth, 200, nowSec);
      expect.unreachable("Expected TPM pre-check to reject with 429");
    } catch (err) {
      expect(err).toBeInstanceOf(GatewayError);
      const gwErr = err as GatewayError;
      expect(gwErr.status).toBe(429);
      expect(gwErr.code).toBe("rate_limit_exceeded");
      expect(gwErr.retryAfterSec).toBe(60);
    }

    // Pre-check 850 + 150 <= 1000 -> passes
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 150, nowSec),
    ).resolves.toBeUndefined();
  });

  it("4. enforces dailyBudgetUsd=0 as unlimited and rejects with 402 budget_exceeded when >= dailyBudgetUsd", async () => {
    const nowSec = Math.floor(Date.parse("2026-12-03T12:00:00Z") / 1000);
    const yesterdaySec = nowSec - 86400;

    // Unlimited tenant (dailyBudgetUsd = 0) never rejects even with high spend
    await recordShadowCost(env.DB, "ten_budget_unlimited", 999.99, nowSec);
    const unlimitedAuth = makeAuth({
      apiKeyId: "key_budget_unlimited",
      tenantId: "ten_budget_unlimited",
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    await expect(
      checkAndIncrementRateLimit(env.DB, unlimitedAuth, 50, nowSec),
    ).resolves.toBeUndefined();

    // Capped tenant (dailyBudgetUsd = 1.5) ignores yesterday's spend and sums today's UTC cost window
    const cappedAuth = makeAuth({
      apiKeyId: "key_budget_capped",
      tenantId: "ten_budget_capped",
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 0,
      dailyBudgetUsd: 1.5,
    });

    await recordShadowCost(env.DB, "ten_budget_capped", 50.0, yesterdaySec);
    await recordShadowCost(env.DB, "ten_budget_capped", 0.9, nowSec - 100);
    await recordShadowCost(env.DB, "ten_budget_capped", 0.5, nowSec - 50);

    // 1.40 < 1.50 -> allowed
    await expect(
      checkAndIncrementRateLimit(env.DB, cappedAuth, 50, nowSec),
    ).resolves.toBeUndefined();

    // Add 0.10 -> 1.50 >= 1.50 -> 402 budget_exceeded
    await recordShadowCost(env.DB, "ten_budget_capped", 0.1, nowSec);

    try {
      await checkAndIncrementRateLimit(env.DB, cappedAuth, 50, nowSec);
      expect.unreachable("Expected 402 budget_exceeded");
    } catch (err) {
      expect(err).toBeInstanceOf(GatewayError);
      const gwErr = err as GatewayError;
      expect(gwErr.status).toBe(402);
      expect(gwErr.code).toBe("budget_exceeded");
      expect(gwErr.retryAfterSec).toBeUndefined();
    }
  });

  it("5. estimateInputTokens uses ceil(len/3.2) and safely handles edge inputs", () => {
    const payload = {
      model: "auto:fastest",
      messages: [{ role: "user", content: "Hello world!" }],
    };
    const expected = Math.ceil(JSON.stringify(payload).length / 3.2);
    expect(estimateInputTokens(payload)).toBe(expected);
    expect(estimateInputTokens({})).toBe(1);
    expect(estimateInputTokens(null)).toBe(0);
    expect(estimateInputTokens(undefined)).toBe(0);

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(estimateInputTokens(circular)).toBe(0);
  });

  it("6. I-3: TPM 429, Budget 402, and exhausted RPD 429 burn 0 RPM and 0 RPD", async () => {
    const nowSec = Math.floor(Date.parse("2026-12-03T12:00:10Z") / 1000);
    const minuteBucket = Math.floor(nowSec / 60);

    // 6a. TPM 429 burns 0 RPM and 0 RPD
    const tpmAuth = makeAuth({
      apiKeyId: "key_burn_tpm",
      tenantId: "ten_burn_tpm",
      rpmLimit: 10,
      rpdLimit: 10,
      tpmLimit: 100,
    });
    await recordActualTokens(env.DB, tpmAuth, 95, 0, nowSec);
    await expect(
      checkAndIncrementRateLimit(env.DB, tpmAuth, 20, nowSec),
    ).rejects.toMatchObject({ status: 429, code: "rate_limit_exceeded" });

    const tpmRpm = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:key_burn_tpm:${minuteBucket}`)
      .first<{ count: number }>();
    const tpmRpd = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_burn_tpm:20261203")
      .first<{ count: number }>();
    expect(tpmRpm).toBeNull();
    expect(tpmRpd).toBeNull();

    // 6b. Budget 402 burns 0 RPM and 0 RPD
    const budgetAuth = makeAuth({
      apiKeyId: "key_burn_budget",
      tenantId: "ten_burn_budget",
      rpmLimit: 10,
      rpdLimit: 10,
      tpmLimit: 10000,
      dailyBudgetUsd: 1.0,
    });
    await recordShadowCost(env.DB, "ten_burn_budget", 1.25, nowSec);
    await expect(
      checkAndIncrementRateLimit(env.DB, budgetAuth, 10, nowSec),
    ).rejects.toMatchObject({ status: 402, code: "budget_exceeded" });

    const budgetRpm = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:key_burn_budget:${minuteBucket}`)
      .first<{ count: number }>();
    const budgetRpd = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_burn_budget:20261203")
      .first<{ count: number }>();
    expect(budgetRpm).toBeNull();
    expect(budgetRpd).toBeNull();

    // 6c. Exhausted RPD 429 burns 0 RPM (and keeps RPD at rpdLimit)
    const rpdAuth = makeAuth({
      apiKeyId: "key_burn_rpd",
      tenantId: "ten_burn_rpd",
      rpmLimit: 10,
      rpdLimit: 1,
      tpmLimit: 10000,
    });
    await checkAndIncrementRateLimit(env.DB, rpdAuth, 10, nowSec);
    await expect(
      checkAndIncrementRateLimit(env.DB, rpdAuth, 10, nowSec),
    ).rejects.toMatchObject({ status: 429, code: "rate_limit_exceeded" });

    const rpdRpm = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:key_burn_rpd:${minuteBucket}`)
      .first<{ count: number }>();
    const rpdRpd = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_burn_rpd:20261203")
      .first<{ count: number }>();
    expect(rpdRpm?.count).toBe(1);
    expect(rpdRpd?.count).toBe(1);
  });

  it("7. I-5: estimateRequestCostUsd and unsampled cost window enforce dailyBudgetUsd without request_logs", async () => {
    expect(estimateRequestCostUsd("cache", "any", 1000, 1000)).toBe(0);
    expect(estimateRequestCostUsd("none", "any", 1000, 1000)).toBe(0);
    expect(estimateRequestCostUsd("groq", "openai/gpt-oss-20b", 0, 0)).toBe(0);
    const groqCost = estimateRequestCostUsd("groq", "openai/gpt-oss-20b", 10000, 5000);
    expect(groqCost).toBeGreaterThan(0);

    const nowSec = Math.floor(Date.parse("2026-12-03T15:00:00Z") / 1000);
    const auth = makeAuth({
      apiKeyId: "key_shadow_cost_1",
      tenantId: "ten_shadow_cost_1",
      rpmLimit: 50,
      rpdLimit: 500,
      tpmLimit: 0,
      dailyBudgetUsd: 0.005,
    });

    await recordShadowCost(env.DB, "ten_shadow_cost_1", 0.004, nowSec);
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 10, nowSec),
    ).resolves.toBeUndefined();

    await recordShadowCost(env.DB, "ten_shadow_cost_1", 0.002, nowSec);
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 10, nowSec),
    ).rejects.toMatchObject({ status: 402, code: "budget_exceeded" });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("8. Cycle 4: collapses RPM + conditional RPD increment into 1 db.batch call and protects RPD on RPM 429", async () => {
    const nowSec = Math.floor(Date.parse("2026-12-03T16:10:15Z") / 1000);
    const minuteBucket = Math.floor(nowSec / 60);
    const auth = makeAuth({
      apiKeyId: "key_cycle4_batch",
      tenantId: "ten_cycle4_batch",
      rpmLimit: 3,
      rpdLimit: 10,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    const preloadedSnapshot = {
      minuteBucket,
      utcDay: "20261203",
      currentRpm: 0,
      currentRpd: 0,
      currentTpm: 0,
      windowMicroUsd: 0,
    };

    const batchSpy = vi.spyOn(env.DB, "batch");
    const prepareSpy = vi.spyOn(env.DB, "prepare");

    // 3 allowed calls: each with preloadedSnapshot issues 1 db.batch call (0 separate pre-SELECT calls)
    for (let i = 0; i < 3; i++) {
      await checkAndIncrementRateLimit(env.DB, auth, 10, nowSec, preloadedSnapshot);
    }
    expect(batchSpy).toHaveBeenCalledTimes(3);
    const selectCostTpmCalls = prepareSpy.mock.calls.filter((c) => {
      const sql = String(c[0]);
      return (
        sql.includes("window_type = 'tpm'") ||
        sql.includes("window_type = 'cost'")
      );
    });
    expect(selectCostTpmCalls).toHaveLength(0);

    // 4th call hits RPM limit in D1 (no preloaded currentRpm): rejected 429 must NOT touch RPD!
    await expect(
      checkAndIncrementRateLimit(env.DB, auth, 10, nowSec, preloadedSnapshot),
    ).rejects.toMatchObject({
      status: 429,
      code: "rate_limit_exceeded",
      retryAfterSec: 45,
    });

    batchSpy.mockRestore();
    prepareSpy.mockRestore();

    const rpdAfter = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_cycle4_batch:20261203")
      .first<{ count: number }>();
    expect(rpdAfter?.count).toBe(3);

    // Saturated RPD (higher RPM limit) still rejects with dayRetryAfterSec
    const rpdSatAuth = makeAuth({
      apiKeyId: "key_cycle4_rpd_sat",
      tenantId: "ten_cycle4_rpd_sat",
      rpmLimit: 10,
      rpdLimit: 2,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    const freshSnap = {
      minuteBucket,
      utcDay: "20261203",
      currentRpm: 0,
      currentRpd: 0,
      currentTpm: 0,
      windowMicroUsd: 0,
    };
    await checkAndIncrementRateLimit(env.DB, rpdSatAuth, 10, nowSec, freshSnap);
    await checkAndIncrementRateLimit(env.DB, rpdSatAuth, 10, nowSec, freshSnap);
    await expect(
      checkAndIncrementRateLimit(env.DB, rpdSatAuth, 10, nowSec, freshSnap),
    ).rejects.toMatchObject({
      status: 429,
      code: "rate_limit_exceeded",
      retryAfterSec: Math.floor(Date.parse("2026-12-04T00:00:00Z") / 1000) - nowSec,
    });
  });

  it("9. Cycle 5: concurrent RPD-429 burst never burns RPM quota and bounds nesting depth", async () => {
    const nowSec = Math.floor(Date.parse("2026-12-03T17:15:20Z") / 1000);
    const minuteBucket = Math.floor(nowSec / 60);
    const rpdBurstAuth = makeAuth({
      apiKeyId: "key_cycle5_rpd_burst",
      tenantId: "ten_cycle5_rpd_burst",
      rpmLimit: 10,
      rpdLimit: 3,
      tpmLimit: 0,
      dailyBudgetUsd: 0,
    });
    const staleSnap = {
      minuteBucket,
      utcDay: "20261203",
      currentRpm: 0,
      currentRpd: 0,
      currentTpm: 0,
      windowMicroUsd: 0,
    };

    const outcomes = await Promise.allSettled(
      Array.from({ length: 12 }, () =>
        checkAndIncrementRateLimit(env.DB, rpdBurstAuth, 10, nowSec, staleSnap),
      ),
    );
    const okCount = outcomes.filter((o) => o.status === "fulfilled").length;
    const rejCount = outcomes.filter((o) => o.status === "rejected").length;
    expect(okCount).toBe(3);
    expect(rejCount).toBe(9);

    for (const o of outcomes) {
      if (o.status === "rejected") {
        expect(o.reason).toMatchObject({
          status: 429,
          code: "rate_limit_exceeded",
          retryAfterSec: Math.floor(Date.parse("2026-12-04T00:00:00Z") / 1000) - nowSec,
        });
      }
    }

    const rpmAfter = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:key_cycle5_rpd_burst:${minuteBucket}`)
      .first<{ count: number }>();
    const rpdAfter = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind("rpd:key_cycle5_rpd_burst:20261203")
      .first<{ count: number }>();
    expect(rpmAfter?.count).toBe(3);
    expect(rpdAfter?.count).toBe(3);

    // Deeply nested JSON (>32 levels) throws 400 invalid_request instead of RangeError
    let deep: unknown = 1;
    for (let i = 0; i < 45; i++) {
      deep = [deep];
    }
    expect(() => estimateInputTokens(deep)).toThrowError(GatewayError);
    try {
      estimateInputTokens(deep);
    } catch (err) {
      expect((err as GatewayError).status).toBe(400);
      expect((err as GatewayError).code).toBe("invalid_request");
    }
  });
});
