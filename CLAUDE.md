@AGENTS.md

# Claude-specific notes (human-owned; keep under 15 lines)

- The Stop hook runs the `stop` commands in .claude/gates.json whenever code changed. If it blocks you, fix the cause. Never weaken the check, the tests, or the hook.
- UI changes are verified by: <e.g. `npm run e2e`, or the Playwright MCP opening http://localhost:5173. Delete this line if there is no UI>
