#!/usr/bin/env node
// claude-kit SessionStart hook (startup | resume | clear | compact).
// It prints a short orientation that Claude receives as context (plain stdout), and stays under ~40 lines:
//   - setup hint if .claude/gates.json is missing or has no check command
//   - a warning when on the base branch, plus the number of uncommitted files
//   - the last Stop-gate status, if it was red or UNVERIFIED
//   - docs/PROGRESS.md (the handoff from the last session), first 30 lines
//   - after compaction, the four rules that matter most
// It always fails open: any error means silence.
import fs from 'node:fs';
import path from 'node:path';
import { readStdinJson, projectDir, loadGates, isGitRepo, git, statePath, readState } from './lib.mjs';

async function main() {
  const input = await readStdinJson();
  const dir = projectDir(input);
  const out = [];
  let cfg = null;
  try { cfg = loadGates(dir); } catch { out.push('claude-kit: .claude/gates.json is not valid JSON. Ask the user to fix it.'); }

  if (!cfg) {
    if (!out.length) out.push('claude-kit: this repo has no .claude/gates.json yet. Suggest the user runs /onboard.');
  } else if (!(cfg.stop || []).some((c) => c && c.run)) {
    out.push('claude-kit: no check command in .claude/gates.json, so the Stop gate cannot verify work. Suggest /onboard.');
  }

  const inGit = isGitRepo(dir);
  if (!inGit) {
    out.push('claude-kit: not a git repository. Suggest `git init` before changing code (git is the undo button).');
  } else {
    const branch = git(dir, ['rev-parse', '--abbrev-ref', 'HEAD']).out.trim();
    const base = (cfg && cfg.baseBranch) || 'main';
    const dirty = git(dir, ['status', '--porcelain']).out.split('\n').filter(Boolean).length;
    if (branch === base || branch === 'main' || branch === 'master') {
      out.push(`Branch: ${branch} (base branch). Before changing code, create a task branch: git switch -c <task-name>.`);
    } else {
      out.push(`Branch: ${branch}.`);
    }
    if (dirty) out.push(`Uncommitted files: ${dirty}.`);
  }

  const st = readState(statePath(dir, inGit));
  if (st.status === 'red' || st.status === 'UNVERIFIED') {
    out.push(`Last Stop-gate result: ${st.status} (${st.reason || 'checks failed'}) at ${st.at || '?'}. Do not claim the work is done until the check passes.`);
  }

  const progress = path.join(dir, 'docs', 'PROGRESS.md');
  if (fs.existsSync(progress)) {
    const lines = fs.readFileSync(progress, 'utf8').split(/\r?\n/);
    const meaningful = lines.filter((l) => l.trim() && !l.startsWith('#') && !/^<!--|-->$/.test(l.trim()) && !/<[a-z ]+>/i.test(l));
    if (meaningful.length) {
      out.push('', 'docs/PROGRESS.md (handoff from the last session):', ...lines.slice(0, 30));
      if (lines.length > 30) out.push('(truncated; read the file for the rest)');
    }
  }

  if (input.source === 'compact') {
    out.push('',
      'Reminder after compaction:',
      '- Done = the check command passed in this session, with its output shown.',
      '- Never weaken, skip or delete tests. If stuck or a guard blocks you, reply "BLOCKED: <reason>".',
      '- Smallest change for the current task only; re-read the active plan in docs/plans/ before continuing.',
      '- No new dependencies, pushes, or edits to .claude/ without asking.');
  }

  if (out.length) process.stdout.write(out.join('\n') + '\n');
  process.exit(0);
}

main().catch(() => process.exit(0));
