import { readD1Migrations, defineWorkersConfig } from "@cloudflare/vitest-pool-workers/config";

const migrations = await readD1Migrations("./migrations");

export default defineWorkersConfig({
  test: {
    setupFiles: ["./test/apply-migrations.ts"],
    poolOptions: {
      workers: {
        wrangler: { configPath: "./wrangler.test.jsonc" },
        miniflare: {
          bindings: {
            ADMIN_TOKEN: "test-admin-token",
            KEY_PEPPER: "test-pepper-32bytes-0123456789abcdef",
            ENVIRONMENT: "test",
            MAX_REQUEST_BYTES: "65536",
            TEST_MIGRATIONS: migrations,
          },
        },
      },
    },
  },
});
