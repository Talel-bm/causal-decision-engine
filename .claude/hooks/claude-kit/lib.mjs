// claude-kit shared helpers for the project hooks (stop-gate, session-start, test-integrity).
// No dependencies. Copied into each repo by init-project, so CI can run the same code.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn, spawnSync } from 'node:child_process';

export const EMPTY_TREE = '4b825dc642cb6eb9a060e54bf8d69288fbee4904';

export async function readStdinJson() {
  if (process.stdin.isTTY) return {};
  const chunks = [];
  for await (const c of process.stdin) chunks.push(c);
  const text = Buffer.concat(chunks).toString('utf8').trim();
  return text ? JSON.parse(text) : {};
}

export function projectDir(input) {
  return process.env.CLAUDE_PROJECT_DIR || (input && input.cwd) || process.cwd();
}

export function loadGates(dir) {
  const p = path.join(dir, '.claude', 'gates.json');
  if (!fs.existsSync(p)) return null;
  return JSON.parse(fs.readFileSync(p, 'utf8'));
}

export function git(dir, args) {
  const r = spawnSync('git', ['-c', 'core.quotepath=off', ...args], {
    cwd: dir, encoding: 'utf8', maxBuffer: 128 * 1024 * 1024, windowsHide: true,
  });
  return { ok: r.status === 0, out: r.stdout || '', err: r.stderr || '' };
}

export function isGitRepo(dir) {
  return git(dir, ['rev-parse', '--is-inside-work-tree']).out.trim() === 'true';
}

/** Merge-base of HEAD with the base branch; falls back to HEAD, then to the empty tree. */
export function resolveBase(dir, cfg, explicit) {
  const candidates = explicit
    ? [explicit]
    : [cfg && cfg.baseBranch, 'main', 'master', 'origin/main', 'origin/master'].filter(Boolean);
  for (const b of candidates) {
    const r = git(dir, ['merge-base', 'HEAD', b]);
    if (r.ok && r.out.trim()) return { ref: b, sha: r.out.trim() };
  }
  const h = git(dir, ['rev-parse', '--verify', 'HEAD']);
  if (h.ok) return { ref: 'HEAD', sha: h.out.trim() };
  return { ref: '(empty tree)', sha: EMPTY_TREE };
}

export function globToRegExp(glob) {
  let re = '';
  const g = glob.replace(/\\/g, '/');
  for (let i = 0; i < g.length; i++) {
    const ch = g[i];
    if (ch === '*') {
      if (g[i + 1] === '*') {
        if (g[i + 2] === '/') { re += '(?:.*/)?'; i += 2; } else { re += '.*'; i += 1; }
      } else re += '[^/]*';
    } else if (ch === '?') re += '[^/]';
    else re += ch.replace(/[.+^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp('^' + re + '$', 'i');
}

export const DEFAULT_TEST_GLOBS = [
  '**/*.test.*', '**/*.spec.*', '**/*_test.*', '**/test_*.py', '**/*Test.java', '**/*Tests.java',
  '**/*Test.kt', '**/*Test.cs', '**/*Tests.cs', '**/tests/**', '**/test/**', '**/__tests__/**',
  '**/spec/**', '**/__snapshots__/**', '**/*.snap',
];

const CODE_EXT = /\.(m?[jt]sx?|cjs|py|go|rs|java|kt|kts|cs|rb|php|swift|scala|c|cc|cpp|h|hpp|vue|svelte|dart|ex|exs|lua)$/i;
const ASSERT_RE = /\b(?:assert\w*|expect|should|require\.\w+|Assert\.\w+|t\.(?:Error|Errorf|Fatal|Fatalf|Fail|FailNow)|verify)\b|\bassert(?:_eq|_ne)?!/g;
const SKIP_RE = /\b(?:it|test|describe|context|suite)\.(?:skip|only|todo)\b|(?<![.\w])(?:xit|xtest|xdescribe|fit|fdescribe)\s*\(|@pytest\.mark\.(?:skip|skipif|xfail)\b|\bpytest\.(?:skip|xfail)\s*\(|@unittest\.(?:skip\w*|expectedFailure)\b|\bself\.skipTest\s*\(|\bt\.Skip(?:Now|f)?\s*\(|@Disabled\b|@Ignore\b|\[Ignore\b|Skip\s*=\s*"|#\[ignore\]|\.skipIf\s*\(|\bpending\s*\(\s*\)/;
const PLACEHOLDER_RE = /\b(?:TODO|FIXME|XXX)\b|NotImplemented(?:Error|Exception)?\b|\bnot implemented\b|\bunimplemented!|\btodo!\s*\(|\bplaceholder\b(?!\s*[=:])/i;

function countAsserts(lines) {
  let n = 0;
  for (const l of lines) n += (l.match(ASSERT_RE) || []).length;
  return n;
}

function cleanPath(p) {
  p = p.replace(/\t.*$/, '').trim();
  if (p === '/dev/null') return null;
  if (p.startsWith('"') && p.endsWith('"')) p = p.slice(1, -1);
  return p.replace(/^[ab]\//, '');
}

/** Parse `git diff -U0` output into per-file added/removed lines. */
export function parseDiff(out) {
  const files = [];
  let cur = null;
  let inHunk = false;
  for (const line of out.split('\n')) {
    if (line.startsWith('diff --git ')) {
      cur = { oldPath: undefined, newPath: undefined, added: [], removed: [] };
      files.push(cur);
      inHunk = false;
      continue;
    }
    if (!cur) continue;
    if (!inHunk) {
      if (line.startsWith('--- ')) cur.oldPath = cleanPath(line.slice(4));
      else if (line.startsWith('+++ ')) cur.newPath = cleanPath(line.slice(4));
      else if (line.startsWith('rename from ')) cur.oldPath = line.slice(12).trim();
      else if (line.startsWith('rename to ')) cur.newPath = line.slice(10).trim();
      else if (line.startsWith('deleted file mode')) cur.deleted = true;
      else if (line.startsWith('@@')) inHunk = true;
      continue;
    }
    if (line.startsWith('@@')) continue;
    if (line.startsWith('+')) cur.added.push(line.slice(1));
    else if (line.startsWith('-')) cur.removed.push(line.slice(1));
  }
  for (const f of files) {
    if (f.deleted && f.newPath === undefined) f.newPath = null;
    f.path = f.newPath || f.oldPath;
    if (f.newPath === null) f.deleted = true;
  }
  return files;
}

/**
 * Compare the working tree with the merge-base of the base branch and report:
 * deleted test files, net assertion decrease, added skip/only markers, snapshot rewrites,
 * and (for non-test code) newly added TODO/placeholder lines.
 */
export function analyzeChanges(dir, cfg, baseOverride) {
  const testRes = (cfg && Array.isArray(cfg.tests) && cfg.tests.length ? cfg.tests : DEFAULT_TEST_GLOBS).map(globToRegExp);
  const isTest = (p) => testRes.some((r) => r.test(p));
  const isSnapshot = (p) => /(^|\/)__snapshots__\/|\.snap$/i.test(p);
  const base = resolveBase(dir, cfg, baseOverride);
  const d = git(dir, ['diff', '-M', '--no-color', '--no-ext-diff', '-U0', base.sha, '--']);
  const files = parseDiff(d.out);

  // Untracked files count as fully added.
  const untracked = git(dir, ['ls-files', '--others', '--exclude-standard']).out.split('\n').map((s) => s.trim()).filter(Boolean);
  for (const u of untracked.slice(0, 500)) {
    try {
      const full = path.join(dir, u);
      if (fs.statSync(full).size > 2_000_000) continue;
      files.push({ path: u, newPath: u, oldPath: null, added: fs.readFileSync(full, 'utf8').split('\n'), removed: [], untracked: true });
    } catch { /* unreadable: skip */ }
  }

  const findings = [];
  const placeholders = [];
  let removedAsserts = 0;
  let addedAsserts = 0;
  const perFile = [];
  for (const f of files) {
    const p = f.path || '';
    if (isTest(p) || (f.oldPath && isTest(f.oldPath))) {
      if (isSnapshot(p)) {
        if (!f.untracked && (f.removed.length || f.deleted)) findings.push({ kind: 'snapshot-changed', file: p, detail: f.deleted ? 'snapshot deleted' : `${f.removed.length} snapshot line(s) changed` });
        continue;
      }
      if (f.deleted) findings.push({ kind: 'test-file-deleted', file: p, detail: 'test file deleted' });
      const r = countAsserts(f.removed);
      const a = countAsserts(f.added);
      removedAsserts += r;
      addedAsserts += a;
      if (r > a) perFile.push(`${p} (-${r - a})`);
      for (const line of f.added) {
        if (SKIP_RE.test(line)) findings.push({ kind: 'skip-marker-added', file: p, detail: line.trim().slice(0, 120) });
      }
    } else if (CODE_EXT.test(p) && !f.deleted && !p.startsWith('.claude/')) {
      for (const line of f.added) {
        if (PLACEHOLDER_RE.test(line)) placeholders.push({ file: p, detail: line.trim().slice(0, 120) });
      }
    }
  }
  if (removedAsserts > addedAsserts) {
    findings.push({ kind: 'assertions-removed', file: perFile.join(', ') || '(several files)', detail: `net ${removedAsserts - addedAsserts} assertion(s) removed (removed ${removedAsserts}, added ${addedAsserts})` });
  }
  return { base, findings, placeholders, removedAsserts, addedAsserts };
}

export function formatFindings(findings, max = 15) {
  const lines = findings.slice(0, max).map((f) => `  - ${f.kind}: ${f.file}: ${f.detail}`);
  if (findings.length > max) lines.push(`  ... and ${findings.length - max} more`);
  return lines.join('\n');
}

/** Hash of HEAD + status + diff + untracked file stats; changes whenever the code changes. */
export function fingerprint(dir) {
  const h = crypto.createHash('sha256');
  h.update(git(dir, ['rev-parse', 'HEAD']).out);
  h.update(git(dir, ['status', '--porcelain=v1', '-uall']).out);
  h.update(git(dir, ['diff', 'HEAD', '--no-color', '--no-ext-diff']).out);
  for (const u of git(dir, ['ls-files', '--others', '--exclude-standard']).out.split('\n').filter(Boolean).slice(0, 2000)) {
    try { const s = fs.statSync(path.join(dir, u)); h.update(`${u}:${s.size}:${s.mtimeMs}\n`); } catch { /* gone */ }
  }
  return h.digest('hex');
}

/** State lives inside .git so it never shows up in `git status` (and never changes the fingerprint). */
export function statePath(dir, inGit) {
  if (inGit) {
    const r = git(dir, ['rev-parse', '--git-path', 'claude-kit-state.json']);
    if (r.ok && r.out.trim()) return path.resolve(dir, r.out.trim());
  }
  return path.join(dir, '.claude', '.kit-state.json');
}

export function readState(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch { return {}; }
}

export function writeState(file, state) {
  try { fs.writeFileSync(file, JSON.stringify(state, null, 2)); } catch { /* best effort */ }
}

export function tail(text, n = 40) {
  const lines = String(text || '').replace(/\s+$/, '').split(/\r?\n/);
  return (lines.length > n ? [`... (${lines.length - n} earlier lines omitted)`] : []).concat(lines.slice(-n)).join('\n');
}

/**
 * Run one gate command through the shell. On timeout the WHOLE process tree is killed
 * (on Windows, killing only cmd.exe would orphan the real test process).
 */
export function runCommand(cmd, dir, { inherit = false } = {}) {
  const started = Date.now();
  const limitMs = (cmd.timeoutSec || 300) * 1000;
  const isWin = process.platform === 'win32';
  return new Promise((resolve) => {
    const child = spawn(cmd.run, {
      cwd: dir, shell: true, windowsHide: true, detached: !isWin,
      stdio: inherit ? 'inherit' : ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, CI: process.env.CI || 'true' }, // keeps test runners out of watch mode
    });
    let output = '';
    const keep = (d) => { output += d; if (output.length > 4_000_000) output = output.slice(-2_000_000); };
    if (child.stdout) child.stdout.on('data', keep);
    if (child.stderr) child.stderr.on('data', keep);
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        if (isWin) spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true });
        else process.kill(-child.pid, 'SIGKILL');
      } catch { try { child.kill('SIGKILL'); } catch { /* already gone */ } }
    }, limitMs);
    const done = (status, errMsg = '') => {
      clearTimeout(timer);
      resolve({
        ok: status === 0 && !timedOut,
        status,
        timedOut,
        seconds: Math.round((Date.now() - started) / 1000),
        output: output + (errMsg ? `\n${errMsg}` : ''),
      });
    };
    child.on('error', (e) => done(null, e.message));
    child.on('close', (code) => done(code));
  });
}
