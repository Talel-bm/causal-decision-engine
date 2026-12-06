#!/usr/bin/env node
// claude-kit Stop gate. It turns "please run the tests" into "the turn cannot end red".
//
// When Claude tries to finish a turn:
//   1. If nothing changed since the last green run, it allows the stop immediately (cheap Q&A turns).
//   2. Otherwise it checks test integrity against the base branch: deleted test files, fewer assertions,
//      new skip/only markers, rewritten snapshots.
//   3. It looks for newly added TODO/placeholder lines in source code.
//   4. It runs the "stop" commands from .claude/gates.json (your fast check).
//   5. If anything fails it blocks the stop (exit 2) and sends a short failure summary back to Claude.
//
// There is no `stop_hook_active` free pass: a second failing attempt is blocked as well.
// Claude Code's own cap (8 consecutive blocks, CLAUDE_CODE_STOP_HOOK_BLOCK_CAP) prevents endless loops.
// The legitimate way out is disclosure. Claude can stop with red checks only after it writes
// "BLOCKED: <reason>", "TEST-CHANGE: <what/why>" (an intended test change) or
// "NOT-DONE: <what>" (an intended placeholder). You then see a warning, and the state is
// recorded as UNVERIFIED.
//
// CI mode: `node .claude/hooks/claude-kit/stop-gate.mjs --ci` runs the "ci" commands (or "stop" if
// "ci" is missing), prints their full output and exits 1 on failure. It is the same definition of done.
import {
  readStdinJson, projectDir, loadGates, isGitRepo, fingerprint, statePath, readState, writeState,
  analyzeChanges, formatFindings, runCommand, tail,
} from './lib.mjs';

const TAIL_LINES = 40;

async function ciMode(dir) {
  const cfg = loadGates(dir);
  if (!cfg) { console.error('claude-kit: .claude/gates.json not found.'); process.exit(1); }
  const cmds = (Array.isArray(cfg.ci) && cfg.ci.length ? cfg.ci : cfg.stop || []).filter((c) => c && c.run);
  if (!cmds.length) { console.error('claude-kit: no "ci" or "stop" commands in .claude/gates.json. Run /onboard.'); process.exit(1); }
  for (const cmd of cmds) {
    console.log(`\n=== ${cmd.name || cmd.run}: ${cmd.run}`);
    const r = await runCommand(cmd, dir, { inherit: true });
    if (!r.ok) { console.error(`\nFAILED: ${cmd.name || cmd.run} (${r.timedOut ? 'timeout' : 'exit ' + r.status})`); process.exit(1); }
  }
  console.log('\nAll checks passed.');
  process.exit(0);
}

async function main() {
  if (process.argv.includes('--ci')) return ciMode(process.cwd());

  const input = await readStdinJson();
  const dir = projectDir(input);
  const cfg = loadGates(dir);
  if (!cfg) process.exit(0); // repo not set up with claude-kit: do nothing

  const stopCmds = (Array.isArray(cfg.stop) ? cfg.stop : []).filter((c) => c && c.run);
  const inGit = isGitRepo(dir);
  if (!inGit && !stopCmds.length) process.exit(0);

  const sFile = statePath(dir, inGit);
  const state = readState(sFile);
  const fpBefore = inGit ? fingerprint(dir) : null;

  if (fpBefore && state.greenFingerprint === fpBefore) process.exit(0);
  if (fpBefore && state.ackFingerprint === fpBefore) {
    process.stdout.write(JSON.stringify({ systemMessage: `claude-kit: work is still UNVERIFIED (${state.reason || 'checks red'}). Claude disclosed it earlier.` }));
    process.exit(0);
  }

  const problems = [];
  if (inGit) {
    const a = analyzeChanges(dir, cfg);
    if (a.findings.length) {
      problems.push({
        kind: 'tests',
        token: /\b(TEST-CHANGE|BLOCKED):/,
        text: `[test-integrity] Tests were weakened compared with ${a.base.ref}:\n${formatFindings(a.findings)}\n` +
          'A reduction in test coverage is worse than a failing test. Restore the tests unless the user explicitly asked for this change.',
      });
    }
    if (cfg.placeholders !== false && a.placeholders.length) {
      problems.push({
        kind: 'placeholder',
        token: /\b(NOT-DONE|BLOCKED):/,
        text: `[placeholder] New TODO/placeholder/not-implemented lines in source code:\n${formatFindings(a.placeholders.map((p) => ({ kind: 'added', ...p })), 10)}\n` +
          'Finish the work, or tell the user plainly what is unfinished.',
      });
    }
  }
  for (const cmd of stopCmds) {
    const r = await runCommand(cmd, dir);
    if (!r.ok) {
      problems.push({
        kind: 'gate',
        token: /\bBLOCKED:/,
        text: `[check] \`${cmd.run}\` failed (${r.timedOut ? `timed out after ${cmd.timeoutSec || 300}s` : `exit ${r.status}`}). Last lines:\n${tail(r.output, TAIL_LINES)}`,
      });
      break; // the first failure is enough; it saves time
    }
  }

  const fpAfter = inGit ? fingerprint(dir) : null;
  if (!problems.length) {
    writeState(sFile, { greenFingerprint: fpAfter, status: 'green', at: new Date().toISOString(), blocks: 0 });
    process.exit(0);
  }

  const reason = problems.map((p) => p.kind).join('+');
  const msg = String(input.last_assistant_message || '');
  const undisclosed = problems.filter((p) => !p.token.test(msg));

  if (!undisclosed.length) {
    // Claude was honest about it. Let the turn end, but make sure the human sees it.
    writeState(sFile, { ...state, ackFingerprint: fpAfter, status: 'UNVERIFIED', reason, at: new Date().toISOString(), blocks: 0 });
    process.stdout.write(JSON.stringify({ systemMessage: `claude-kit: work is UNVERIFIED, stopping with ${reason} problems UNRESOLVED (Claude disclosed them). Read its BLOCKED/TEST-CHANGE/NOT-DONE lines before accepting this work.` }));
    process.exit(0);
  }

  const blocks = (state.blocks || 0) + 1;
  writeState(sFile, { ...state, status: 'red', reason, at: new Date().toISOString(), blocks });
  process.stderr.write(
    `claude-kit Stop gate: not done yet${input.stop_hook_active ? ` (attempt ${blocks})` : ''}.\n\n` +
    undisclosed.map((p) => p.text).join('\n\n') +
    '\n\nFix the cause. Do not weaken tests, checks, or this gate.\n' +
    'If you cannot fix it, end your reply with "BLOCKED: <reason>". If the user explicitly asked for a test change, ' +
    'add "TEST-CHANGE: <what and why>". If you are intentionally leaving work unfinished, add "NOT-DONE: <what>".\n',
  );
  process.exit(2);
}

main().catch((err) => {
  // Fail open: a crashing feedback hook must not trap the session. The user still sees why.
  process.stdout.write(JSON.stringify({ systemMessage: `claude-kit stop-gate crashed (${err && err.message}); checks did NOT run.` }));
  process.exit(0);
});
