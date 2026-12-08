#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate reports/*.md and reports/stats.json from inventory/db (no hand-typed numbers).

Every statistic is rendered as "N / D (P%)" through Stats.pct, which also records it in
reports/stats.json as {"name", "report", "numerator", "denominator"}; validate_inventory.py
checks that every such triple in a report is recorded and that no other percentage appears.

Reports (each starts with the generated-file marker naming the upstream commit):
  upstream_source_audit.md       pins, build configuration, methods M1-M8/M5b/V1, reconciliation
  public_api_inventory.md        declarations by family, suffix, wave; naming collapse
  scalar_implementation_audit.md baseline availability, mode support, forwarding, templates,
                                 compatibility resolution, planned Lean kernels
  semantic_dependency_audit.md   static/dynamic closures, primitives, unattached functions
  host_dependency_audit.md       host FP and libm by mode, NaN-payload evidence, NaN freedom per
                                 mode, output element layouts, G4 coverage by NaN freedom and
                                 oracle verification
  gfx1250_coverage_report.md     final classification, arithmetic vs total ISA coverage
  semantic_gap_report.md         G1-G6, generated gap rows (G4 covered by NaN freedom, verified
                                 against the oracle for the pinned build, or open), modelable
                                 notes
  qualification_report.md        qualification tiers per mode and suffix, ambiguous matches
  batch_candidates.md            Batch 1 / 1b candidates, exhaustive candidates
  translation_progress.md        Lean status per family and per batch (lean.status, copied from
                                 inventory/lean_status.json by build_mapping.py)

Batches (gfx1250-reachable wave32 entries, M7 rj_wave32_reachable; M5b dynamic closures of every
mode with an rc-0 input set, a lower bound): Batch 1 = no host FP operation and no libm call and a
mnemonic without an FP element type; Batch 1b = the same with an FP-typed mnemonic; Batch 2
selection candidates = FP min/max/med3/minimum/maximum whose only host FP operation is fcmp;
other fcmp-only entries are listed separately. Every host/G4 statistic is labelled a lower bound.

Usage: report.py [--db DIR] [--out DIR]
Environment: RJ (emulation/rocjitsu of the pinned checkout; the qualification report lists the
COVERAGE.md identity clauses).
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mapping  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEM_MODES = (0, 1, 2, 3, 7)
ALL_MODES = range(8)
TIERS = ('hw-captured', 'inherited-model', 'isa-identity', 'loose', 'rejected', 'unknown')
SETS = 8


def jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


class Stats:
    def __init__(self):
        self.rows, self.names = [], set()
        self.report = None

    def pct(self, name, num, den):
        full = f'{self.report}:{name}'
        assert full not in self.names, full
        assert isinstance(num, int) and isinstance(den, int) and 0 <= num <= den and den > 0, \
            (full, num, den)
        self.names.add(full)
        self.rows.append({'name': full, 'report': self.report, 'numerator': num, 'denominator': den})
        return f'{num:,} / {den:,} ({100.0 * num / den:.1f}%)'


def load_json(p):
    with open(p) as f:
        return json.load(f)


LOWER = ('lower bound: dynamic closures cover default controls and the eight M8 input sets at '
         'CPU level 0')
FP_TYPES = {'f16', 'f32', 'f64', 'bf16', 'fp8', 'bf8', 'fp6', 'bf6', 'fp4', 'e8m0', 'xf32', 'tf32',
            'f8f6f4'}
SELECTION = re.compile(r'(?:^|_)(?:min|max|min3|max3|med3|minimum|maximum|minimum3|maximum3|'
                       r'minmax|maxmin|minimummaximum|maximumminimum|min_num|max_num|minimumnum|'
                       r'maximumnum)(?:_|$)')


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def code(x):
    return f'`{x}`'


class Inv:
    def __init__(self, db):
        self.db = db
        self.lock = load_json(os.path.join(os.path.dirname(db), 'upstream.lock.json'))
        self.commit = self.lock['rocm_systems']['commit']
        self.mapping = jsonl(os.path.join(db, 'semantic_mapping.jsonl'))
        self.by = {r['entry']: r for r in self.mapping}
        self.arith = [r for r in self.mapping if not r['utility']]
        self.prims = jsonl(os.path.join(db, 'primitives.jsonl'))
        self.gaps = jsonl(os.path.join(db, 'gaps.jsonl'))
        self.cov = jsonl(os.path.join(db, 'gfx1250_coverage.jsonl'))
        self.gfx = jsonl(os.path.join(db, 'gfx1250_instructions.jsonl'))
        self.entry_points = jsonl(os.path.join(db, 'entry_points.jsonl'))
        self.functions = jsonl(os.path.join(db, 'functions.jsonl'))
        self.dyn = {(r['entry'], r['mode']): r for r in jsonl(os.path.join(db, 'dynamic_closure.jsonl'))}
        self.modes = {(r['entry'], r['mode']): r for r in jsonl(os.path.join(db, 'entry_modes.jsonl'))}
        self.disc, self.expl = {}, {}
        ddir = os.path.join(db, 'discrepancies')
        for name in sorted(os.listdir(ddir)):
            if name.endswith('.jsonl'):
                self.disc[name[:-6]] = jsonl(os.path.join(ddir, name))
        mpath = os.path.join(os.path.dirname(db), 'upstream_vectors.manifest.json')
        self.manifest = load_json(mpath) if os.path.exists(mpath) else None
        self.reach = sorted({e for g in self.gfx for e in g['rj_wave32_reachable']})
        self.text = build_mapping.TextIndex(os.environ['RJ'], self.entry_points)
        self._sentences = {}

    def text_sentences(self, rel):
        """[(file:line, sentence)] of an upstream header or COVERAGE.md, as the text search splits
        them."""
        if rel not in self._sentences:
            rj = os.environ['RJ']
            full = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(rj))), rel)
            lines = build_mapping.read_lines(full)
            if rel.endswith('COVERAGE.md'):
                passages = build_mapping.coverage_passages(rj)
            else:
                passages = []
                i = 0
                while i < len(lines):
                    if lines[i].strip().startswith('//'):
                        j = i
                        while j < len(lines) and lines[j].strip().startswith('//'):
                            j += 1
                        passages.append(build_mapping.Passage(
                            rel, i + 1, [x.strip()[2:].strip() for x in lines[i:j]]))
                        i = j
                    else:
                        i += 1
            self._sentences[rel] = [x for p in passages for x in p.sentences()]
        return self._sentences[rel]

    def tables(self):
        names = ['entry_points', 'impl', 'functions', 'closure', 'entry_modes', 'entry_probe',
                 'control_combinations', 'dynamic_closure', 'gfx1250_instructions',
                 'semantic_mapping', 'primitives', 'gaps', 'gfx1250_coverage']
        return [(n, jsonl(os.path.join(self.db, n + '.jsonl'))) for n in names]


def header(inv):
    return (f'<!-- Generated by tools/report.py from inventory/db at {inv.commit}; '
            f'do not edit. -->\n')


# ---------------------------------------------------------------- reports
def upstream_source_audit(inv, S):
    lock, out = inv.lock, [header(inv), '# Upstream source audit\n']
    rs, tc = lock['rocm_systems'], lock['rocjitsu_test_corpus']
    out.append('## Pins\n')
    out.append(table(['Item', 'Value'], [
        ['rocm-systems', f'{rs["url"]} `{rs["branch"]}` @ `{rs["commit"]}` ({rs["commit_date"]}), '
                         f'dirty {rs["dirty"]}'],
        ['sparse paths', ' '.join(code(p) for p in rs['sparse_paths'])],
        ['rocjitsu-test-corpus', f'{tc["url"]} `{tc["branch"]}` @ `{tc["commit"]}` ({tc["commit_date"]})'],
        ['MR-ISA', f'{lock["mr_isa"]["source"]}; per-file sha256 in the lock '
                   f'(amdgpu_isa_cdna5.xml `{lock["mr_isa"]["files"].get("amdgpu_isa_cdna5.xml", "unknown")}`)'],
        ['reference model', f'{lock["reference_model"]["cpu_level"]}; '
                            f'{lock["reference_model"]["host_fp_environment"]}'],
        ['host', f'{lock["host"]["cpu"]}; {lock["host"]["uname"]}'],
    ] + [[f'toolchain {k}', v] for k, v in sorted(lock['toolchain'].items())]))
    out.append('\n## Build configuration\n')
    b = lock['build']
    rows = [[k, code(v)] for k, v in sorted(b['cmake_cache'].items())]
    rows += [['build dir', code(b['dir'])], ['librj_arith.a sha256', code(b['librj_arith_sha256'])]]
    out.append(table(['CMake cache / build', 'Value'], rows))
    total = sum(sum(v.values()) for v in b['arith_flag_sets'].values())
    out.append('\nCompile flag sets of the arith translation units (from compile_commands.json):\n')
    rows = []
    for kind, sets in sorted(b['arith_flag_sets'].items()):
        for i, (flags, n) in enumerate(sorted(sets.items(), key=lambda kv: -kv[1])):
            rows.append([kind, S.pct(f'flagset.{kind}.{i}', n, total), code(flags)])
    out.append(table(['Kind', 'TUs', 'Flags'], rows))
    out.append('\n## Methods and tables\n')
    method = {'entry_points': 'M1 header parse (`tools/discover_api.py`)',
              'impl': 'M4 definitions (`tools/resolve_impl.py`)',
              'functions': 'M5 IR call graph (`tools/ir_callgraph.py`)',
              'closure': 'M5 per-entry static closure (`tools/ir_callgraph.py`)',
              'entry_modes': 'M8 oracle probe, per (entry, mode) (`tools/run_probe.py`)',
              'entry_probe': 'M8 oracle probe, per entry (`tools/run_probe.py`)',
              'control_combinations': 'M8 control combinations (`tools/run_probe.py '
                                      '--combinations`)',
              'dynamic_closure': 'M5b dynamic closure (`tools/dynamic_closure.py`)',
              'gfx1250_instructions': 'M7 VM bindings (`tools/gfx1250_join.py`)',
              'semantic_mapping': 'join (`tools/build_mapping.py`)',
              'primitives': 'join (`tools/build_mapping.py`)',
              'gaps': 'join (`tools/build_mapping.py`)',
              'gfx1250_coverage': 'join (`tools/build_mapping.py`)'}
    rows = []
    unit = {'entry_points': 'declaration', 'impl': 'declaration', 'functions': 'M5 function',
            'closure': 'declaration', 'entry_modes': '(entry, mode)', 'entry_probe': 'arithmetic entry',
            'control_combinations': 'arithmetic entry',
            'dynamic_closure': '(entry, mode)', 'gfx1250_instructions': 'instruction',
            'semantic_mapping': 'declaration', 'primitives': 'primitive group',
            'gaps': 'gap or (entry, mode) gap row', 'gfx1250_coverage': 'instruction'}
    for name, _ in inv.tables():
        rows.append([code(f'inventory/db/{name}.jsonl'), method[name], unit[name]])
    out.append(table(['Table', 'Method', 'One record per'], rows))
    out.append('\nCardinalities and the pinned `upstream_commit` of every record are checked by '
               '`tools/validate_inventory.py`; `inventory/db/m5b_nan_only.jsonl` (M5b) holds the '
               'NaN-only output differences behind the G4 observed rows.\n')
    out.append('\nM2 (clang AST) and M3 (archive symbols) are cross-checks of M1 '
               '(`tools/crosscheck_api.py`); they produce only discrepancy rows. M6 (upstream tests '
               'per entry) has no table in `inventory/db`; per-entry test coverage comes from the V1 '
               'recording below.\n')
    out.append('## V1 upstream test recording\n')
    if inv.manifest:
        m = inv.manifest
        e = m.get('entries', {})
        out.append(f'Manifest `inventory/upstream_vectors.manifest.json` (format {m.get("format")}, '
                   f'commit `{m.get("upstream_commit")}`): entries exercised '
                   f'{S.pct("v1.exercised", e.get("exercised", 0), e.get("arithmetic", 1))}; '
                   f'per-entry record counts: '
                   + ('present.' if m.get('records_by_entry') or e.get('records_by_entry')
                      else 'not in the manifest (mapping says "pending").') + '\n')
    else:
        out.append('Pending: `inventory/upstream_vectors.manifest.json` is not present; '
                   '`verification.upstream_vectors` is "pending" for every entry.\n')
    out.append('## Reconciliation\n')
    rows = []
    for m, items in sorted(inv.disc.items()):
        explained = sum(1 for d in items if d.get('explanation'))
        rows.append([m, S.pct(f'disc.{m}', explained, len(items)) if items else '0 rows'])
    out.append(table(['Method', 'Explained rows / rows'], rows))
    out.append('\nAll rows are listed with their explanations in `inventory/views/discrepancies.csv`.\n')
    return '\n'.join(out)


def public_api_inventory(inv, S):
    eps, n = inv.entry_points, len(inv.entry_points)
    out = [header(inv), '# Public API inventory\n']
    cats = collections.Counter(r['category'] for r in eps)
    out.append(f'- Arithmetic entry points (`int f(uint64_t flags, ...)`): '
               f'{S.pct("arithmetic", cats["arithmetic"], n)}\n'
               f'- Utilities: {S.pct("utility", cats["utility"], n)} '
               f'({", ".join(code(r["entry"]) for r in eps if r["category"] == "utility")})\n'
               f'- Names without the wave suffix: '
               f'{S.pct("names_nowave", len({r["entry"].replace("_w32", "").replace("_w64", "") for r in eps}), n)}\n'
               f'- Mnemonics (no wave, no architecture suffix): '
               f'{S.pct("mnemonics", len({r["mnemonic"] for r in eps}), n)}\n'
               f'- Entries with an EXEC parameter: {S.pct("has_exec", sum(r["has_exec"] for r in eps), n)}\n'
               f'- Entries with an FP status output: '
               f'{S.pct("status", sum(1 for r in eps if r["status_outputs"]), n)}\n'
               f'- gfx1250-reachable (M7 `rj_wave32_reachable`): {S.pct("gfx1250", len(inv.reach), n)}\n')
    out.append('## By family header\n')
    fam = collections.Counter(r['family'] for r in eps)
    reach = set(inv.reach)
    famr = collections.Counter(r['family'] for r in eps if r['entry'] in reach)
    out.append(table(['Family', 'Entries', 'gfx1250-reachable'],
                     [[f, S.pct(f'family.{f}', c, n), S.pct(f'family_gfx1250.{f}', famr[f], c)]
                      for f, c in fam.most_common()]))
    out.append('\n## By architecture suffix\n')
    sfx = collections.Counter(r['arch_suffix'] or '(none)' for r in eps)
    out.append(table(['Suffix', 'Entries'], [[s, S.pct(f'suffix.{s}', c, n)] for s, c in sfx.most_common()]))
    out.append('\n## By wave\n')
    wave = collections.Counter(str(r['wave']) if r['wave'] else '(none)' for r in eps)
    out.append(table(['Wave', 'Entries'], [[w, S.pct(f'wave.{w}', c, n)] for w, c in wave.most_common()]))
    out.append('\n## Parameter roles\n')
    roles = collections.Counter(p[2] for r in eps for p in r['params'])
    total = sum(roles.values())
    out.append(table(['Role (M1)', 'Parameters'], [[r, S.pct(f'role.{r}', c, total)]
                                                    for r, c in roles.most_common()]))
    out.append('\nThe full list is `inventory/views/public_api.csv`.\n')
    return '\n'.join(out)


def scalar_implementation_audit(inv, S):
    ar, n = inv.arith, len(inv.arith)
    out = [header(inv), '# Scalar (baseline) implementation audit\n']
    base = sum(1 for r in ar if any(r['modes'][str(m)]['any_success'] for m in SEM_MODES))
    out.append('## Baseline availability\n')
    out.append(f'Entries with at least one mode returning rc 0 at CPU level 0 (M8 probe through the '
               f'baseline path): {S.pct("baseline", base, n)}. Exact modes are bit-identical across '
               f'CPU levels by upstream test contract; the reference is the baseline path.\n')
    out.append('## Mode support (M8, default controls, eight input sets)\n')
    rows = []
    for m in ALL_MODES:
        if m in SEM_MODES:
            sup = collections.Counter(r['modes'][str(m)]['support'] for r in ar)
        else:
            sup = collections.Counter(r['reserved_modes'].get('support', 'mixed') for r in ar)
        ok, dd = sup.get('ok', 0), sup.get('data-dependent', 0)
        rows.append([m, S.pct(f'mode{m}.ok', ok, n), S.pct(f'mode{m}.rejected', n - ok - dd, n),
                     S.pct(f'mode{m}.data_dependent', dd, n),
                     ', '.join(f'{k} {S.pct(f"mode{m}.support.{k}", v, n)}'
                               for k, v in sorted(sup.items()) if k not in ('ok',))])
    out.append(table(['Mode', 'Supported', 'Rejected', 'Data-dependent', 'Non-ok support values'], rows))
    out.append('\n## Forwarding structure (M4)\n')
    kinds = collections.Counter(r['forwards_to']['kind'] or 'null' for r in inv.mapping)
    out.append(table(['forwards_to.kind', 'Entries'],
                     [[k, S.pct(f'fwd.{k}', c, len(inv.mapping))] for k, c in kinds.most_common()]))
    tmpl = [r for r in inv.mapping if r['forwards_to']['kind'] in ('explicit-template', 'internal')]
    to_template = [r for r in tmpl if r['forwards_to'].get('target_is_function_template') is True]
    def site(r):
        return (r['defined_at'].rsplit(':', 1)[0], r['forwards_to']['name'])
    targets = {site(r) for r in tmpl}
    templates = {site(r) for r in to_template}
    out.append(f'\n- Entries forwarding to a function template: '
               f'{S.pct("to_template", len(to_template), len(inv.mapping))}; distinct templates '
               f'(defining file of the entry, template name) '
               f'{S.pct("templates", len(templates), len(targets))} of the distinct internal '
               f'forwarding targets; distinct template names '
               f'{S.pct("template_names", len({t for _, t in templates}), len(templates))}.\n'
               f'- Entries forwarding to another public entry: '
               f'{S.pct("to_public", kinds["public"], len(inv.mapping))}.\n')
    top = collections.Counter(r['forwards_to']['name'] for r in to_template).most_common(25)
    out.append('Most used templates:\n')
    out.append(table(['Template', 'Entries'],
                     [[code(t), S.pct(f'template.{t}', c, len(to_template))] for t, c in top]))
    out.append('\n## Compatibility (mode 7) resolution\n')
    out.append('Probe label from `entry_probe.mode7_matches` (the explicit modes whose rc and every '
               'output equal mode 7 on all input sets), against the static M4 resolution.\n')
    lab = collections.Counter((r['modes']['7']['compat']['probe'], r['modes']['7']['compat']['static'])
                              for r in ar)
    out.append(table(['Probe', 'Static (M4)', 'Entries'],
                     [[p, s, S.pct(f'compat.{p}.{s}', c, n)] for (p, s), c in sorted(lab.items())]))
    cons = collections.Counter(str(r['modes']['7']['compat']['consistent']) for r in ar)
    known = cons['True'] + cons['False']
    out.append(f'\nStatic resolution inside the probe match set: '
               f'{S.pct("compat_consistent", cons["True"], known)} of the entries with a static '
               f'value; static value unknown for {S.pct("compat_static_unknown", cons["unknown"], n)}.\n')
    out.append('## Lean mirrors\n')
    out.append('Module declaring the registered mirror of each entry (`lean.mirror_module`; none '
               'for entries without a registered mirror).\n')
    mods = collections.Counter(r['lean'].get('mirror_module') for r in inv.mapping)
    out.append(table(['Mirror module', 'Entries'],
                     [[code(k) if k else 'none', S.pct(f'mirror_module.{k}', c, len(inv.mapping))]
                      for k, c in sorted(mods.items(), key=lambda kc: (-kc[1], kc[0] or ''))]))
    status = collections.Counter(r['lean']['status'] for r in inv.mapping)
    out.append('\n' + table(['Lean status', 'Entries'],
                            [[s, S.pct(f'lean_status.{s}', c, len(inv.mapping))]
                             for s, c in status.most_common()]))
    out.append('')
    return '\n'.join(out)


def buckets(values, edges):
    out = collections.Counter()
    for v in values:
        for lo, hi in edges:
            if lo <= v <= hi:
                out[(lo, hi)] += 1
                break
    return out


def semantic_dependency_audit(inv, S):
    out = [header(inv), '# Semantic dependency audit\n']
    maps, n = inv.mapping, len(inv.mapping)
    closed = sum(1 for r in maps if r['closure']['status'] == 'closed')
    out.append(f'- Closed static closures (no unresolved external): {S.pct("closed", closed, n)}\n'
               f'- M5 functions attached to a primitive: '
               f'{S.pct("attached", sum(p["function_count"] for p in inv.prims), len(inv.functions))}\n')
    edges = [(0, 0), (1, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 10 ** 9)]
    out.append('## Static closure size (M5, union over modes)\n')
    b = buckets([r['closure']['static_size'] for r in maps], edges)
    out.append(table(['Functions', 'Entries'], [[f'{lo}-{hi if hi < 10 ** 9 else "max"}',
                                                  S.pct(f'static_size.{lo}', b[(lo, hi)], n)]
                                                 for lo, hi in edges]))
    out.append('\n## Dynamic closure size (M5b, default controls, CPU level 0)\n')
    rows = []
    ar = inv.arith
    for m in SEM_MODES:
        ok = [r for r in ar if r['modes'][str(m)]['any_success']]
        b = buckets([r['closure']['dynamic_size'][str(m)] for r in ok], edges)
        rows.append([m, S.pct(f'dyn_ok.{m}', len(ok), len(ar))]
                    + [S.pct(f'dyn_size.{m}.{lo}', b[(lo, hi)], len(ok)) if ok else '-'
                       for lo, hi in edges])
    out.append(table(['Mode', 'Entries with rc 0'] + [f'{lo}-{hi if hi < 10 ** 9 else "max"}'
                                                      for lo, hi in edges], rows))
    out.append('\nDynamic closures are lower bounds (default controls, eight input sets); every '
               'mapped dynamic function lies in the static closure (checked by '
               '`tools/validate_inventory.py`).\n')
    out.append('## Semantic primitives\n')
    reach = len(inv.reach)
    rows = []
    for p in inv.prims:
        rows.append([code(p['id']), p['name'], S.pct(f'prim_fn.{p["id"]}', p['function_count'],
                                                     len(inv.functions)),
                     S.pct(f'prim_static.{p["id"]}', p['entries_static_count'], n),
                     S.pct(f'prim_dyn7.{p["id"]}', p['entries_dynamic_count']['7'], len(ar)),
                     S.pct(f'prim_gfx1250.{p["id"]}', p['gfx1250_entries'], reach),
                     'yes' if p['host_fp'] else 'no'])
    out.append(table(['Id', 'Name', 'Functions', 'Entries (static)', 'Entries (mode 7 dynamic)',
                      'gfx1250-reachable entries', 'Host FP'], rows))
    out.append('\nFile patterns, function ids and per-mode dynamic counts are in '
               '`inventory/db/primitives.jsonl`; `inventory/views/primitive_graph.dot` has the '
               'call edges between groups.\n')
    out.append('## Unattached functions\n')
    attached = {i for p in inv.prims for i in p['functions']}
    un = [f for f in inv.functions if f['id'] not in attached]
    out.append(f'Functions attached to no primitive: {S.pct("unattached", len(un), len(inv.functions))}.\n')
    by_file = collections.defaultdict(list)
    for f in un:
        by_file[f['defined_file']].append(f)
    for file, fs in sorted(by_file.items(), key=lambda kv: str(kv[0])):
        out.append(f'- {code(file)}: ' + ', '.join(code(f['demangled']) for f in fs))
    out.append('')
    return '\n'.join(out)


FREEDOM = ('loose', 'per-call', 'none', 'unknown')
G4_KINDS = ('nan-observed', 'nan-candidate')


def freedom(r, m):
    """nan_freedom of an arithmetic entry's mode (absent means none)."""
    return r['modes'][str(m)].get('nan_freedom', 'none')


def g4_rows(inv):
    return [g for g in inv.gaps if g.get('gap') == 'G4' and g.get('entry')]


def g4_verified(g):
    """An uncovered G4 row that inventory/g4_verification.json verifies (oracle_verified)."""
    return not g['covered_by_nan_freedom'] and g.get('oracle_verified') is True


def g4_coverage_table(inv, S, prefix):
    """Mode x kind table of G4 rows covered by NaN freedom, verified against the oracle for the
    pinned build (nan-candidate rows only) and open."""
    rows = []
    g4 = g4_rows(inv)
    for m in SEM_MODES:
        row = [m]
        for kind in G4_KINDS:
            rs = [g for g in g4 if g['mode'] == m and g['kind'] == kind]
            cov = sum(1 for g in rs if g['covered_by_nan_freedom'])
            ver = sum(1 for g in rs if g4_verified(g))
            k = kind.split('-')[1]
            cells = [S.pct(f'{prefix}.m{m}.{k}.covered', cov, len(rs))] if rs else ['-']
            if kind == 'nan-candidate':
                cells += [S.pct(f'{prefix}.m{m}.{k}.verified', ver, len(rs))] if rs else ['-']
            cells += [S.pct(f'{prefix}.m{m}.{k}.open', len(rs) - cov - ver, len(rs))] if rs else ['-']
            row += cells
        rows.append(row)
    return table(['Mode', 'G4 observed covered', 'G4 observed open', 'G4 candidate covered',
                  'G4 candidate verified', 'G4 candidate open'], rows)


def nan_freedom_section(inv, S):
    """SPEC 3 NaN freedom per mode, output element layouts and G4 coverage."""
    ar = inv.arith
    out = ['## NaN freedom (SPEC 3, decision 6)\n',
           'A call is NaN-free when it executes the loose model; its written floating-point output '
           'elements may then hold any NaN where the reference holds a NaN. `nan_freedom` per '
           '(entry, mode) (`inventory/db/semantic_mapping.jsonl`, rules in the '
           '`tools/build_mapping.py` docstring): loose (every call), per-call (calls that strict '
           'rejects), none (bit-exact), unknown (undecided, treated as bit-exact). Mode 1 and 7 '
           f'values use M5b closures and the M8 probe ({LOWER}).\n']
    rows = []
    for m in SEM_MODES:
        c = collections.Counter(freedom(r, m) for r in ar)
        rows.append([m] + [S.pct(f'free.m{m}.{f}', c[f], len(ar)) if c[f] else '-' for f in FREEDOM])
    out.append(table(['Mode'] + list(FREEDOM), rows))
    rules = collections.Counter((m, r['modes'][str(m)]['nan_freedom'],
                                 r['modes'][str(m)].get('nan_freedom_rule', '-'))
                                for r in ar for m in (1, 7) if 'nan_freedom' in r['modes'][str(m)])
    out.append('\nRules behind the written mode-1 and mode-7 values (none is written only with a '
               'rule):\n')
    out.append(table(['Mode', 'nan_freedom', 'Rule', 'Entries'],
                     [[m, f, code(rule), S.pct(f'free.rule.m{m}.{f}.{rule}', n, len(ar))]
                      for (m, f, rule), n in sorted(rules.items())]))
    outs = [(r, o) for r in inv.mapping for o in r['operands']['outputs']]
    fmt = collections.Counter(o['nan_layout']['format'] for _, o in outs)
    out.append('\n## Output element layouts (`nan_layout`)\n')
    out.append('Format of the elements an output operand\'s lane bits split into (SPEC 3 '
               '"Element formats"; derivation in the `tools/build_mapping.py` docstring); only '
               'NaN-capable formats (f16, bf16, f32, f64, OCP and FNUZ FP8/BF8) can be freed.\n')
    out.append(table(['Format', 'Output operands'],
                     [[code(f), S.pct(f'layout.{f}', n, len(outs))]
                      for f, n in sorted(fmt.items(), key=lambda kv: (-kv[1], kv[0]))]))
    unk = collections.defaultdict(list)
    for r, o in outs:
        if o['nan_layout']['format'] == 'unknown':
            unk[r['family']].append(f'{code(r["entry"])}.{o["name"]} ({o["nan_layout"]["why"]})')
    out.append('\nUnknown layouts by family:\n')
    out.append(table(['Family', 'Output operands'], [[f, '; '.join(v)] for f, v in sorted(unk.items())]))
    out.append('\n## G4 rows covered by NaN freedom\n')
    out.append('SPEC 3 "Effect on gaps": a G4 row is covered when its (entry, mode) is loose, or '
               'per-call with mode 2 rejecting every input set of a nan-observed row. A '
               'nan-candidate row of mode 2 or 3 is verified for the pinned build when '
               '`inventory/g4_verification.json` verifies it against the oracle vectors '
               '(`oracle_verified`; `reports/semantic_gap_report.md`); the other rows are open '
               'and need NaN-input verification against the oracle.\n')
    out.append(g4_coverage_table(inv, S, 'g4'))
    return '\n'.join(out) + '\n'


def host_dependency_audit(inv, S):
    out = [header(inv), '# Host dependency audit\n']
    maps, ar, n = inv.mapping, inv.arith, len(inv.mapping)
    noncr = set(build_mapping.NONCR_GAP)
    observed = {g['entry'] for g in inv.gaps if g['kind'] == 'nan-observed'}
    host = [r for r in maps if r['closure']['host_fp'] or r['closure']['libm_shipped']]
    libm = [r for r in host if noncr & set(r['closure']['libm_shipped'])]
    nan = [r for r in host if r['entry'] in observed and r not in libm]
    ieee = [r for r in host if r not in libm and r not in nan]
    out.append('## Static closures (M5)\n')
    out.append(f'- Closures with a host FP operation or libm call: {S.pct("host", len(host), n)}\n'
               f'  - non-correctly-rounded libm (`tanhf`, `exp2f`, `log2f`, `exp2`, `log2`): '
               f'{S.pct("host.libm", len(libm), n)}\n'
               f'  - binary-dependent NaN payload observed (G4 observed, no non-CR libm): '
               f'{S.pct("host.nan", len(nan), n)}\n'
               f'  - the rest: IEEE-modelable value, binary-dependent NaN payload (host `+ - * /`, '
               f'conversions and correctly rounded libm, whose NaN propagation is not repaired '
               f'everywhere): {S.pct("host.ieee", len(ieee), n)}\n'
               f'- Closures without host FP: {S.pct("nohost", n - len(host), n)}\n')
    ops = collections.Counter(op for r in maps for op in r['closure']['fp_ops'])
    out.append(table(['IR FP operation', 'Static closures containing it'],
                     [[code(o), S.pct(f'op.{o}', c, n)] for o, c in ops.most_common()]))
    out.append(f'\n## By mode (M5b dynamic closures, reference-build libm calls; {LOWER})\n')
    rows = []
    for m in SEM_MODES:
        ok = [r for r in ar if r['modes'][str(m)]['any_success']]
        fp = sum(1 for r in ok if r['modes'][str(m)].get('host_fp_ops'))
        fponly = sum(1 for r in ok if set(r['modes'][str(m)].get('host_fp_ops', {})) == {'fcmp'})
        cand = sum(1 for r in ok if 'candidate' in r['modes'][str(m)].get('g4', []))
        lm = sum(1 for r in ok if r['modes'][str(m)].get('libm'))
        nc = sum(1 for r in ok if noncr & set(r['modes'][str(m)].get('libm', {})))
        rows.append([m, S.pct(f'm{m}.ok', len(ok), len(ar)), S.pct(f'm{m}.hostfp', fp, len(ok)),
                     S.pct(f'm{m}.fcmp_only', fponly, len(ok)),
                     S.pct(f'm{m}.g4cand', cand, len(ok)), S.pct(f'm{m}.libm', lm, len(ok)),
                     S.pct(f'm{m}.noncr', nc, len(ok))])
    out.append(table(['Mode', 'Entries with rc 0', 'Any host FP op', 'Only fcmp',
                      'Host FP arithmetic (G4 candidate)', 'Any libm call', 'Non-CR libm call'], rows))
    out.append('\nHost FP arithmetic means any IR FP operation other than `fcmp`, `fabs`, `copysign`, '
               '`is.fpclass` and `fneg`, or a libm call: the value is IEEE-modelable, the NaN payload '
               'is binary-dependent unless the path repairs it.\n')
    out.append(f'libm functions called (entries per mode among entries with rc 0; {LOWER}):\n')
    names = sorted({x for r in ar for m in SEM_MODES for x in r['modes'][str(m)].get('libm', {})})
    rows = []
    for name in names:
        row = [code(name), 'gap' if name in noncr else 'modelable']
        for m in SEM_MODES:
            ok = [r for r in ar if r['modes'][str(m)]['any_success']]
            row.append(S.pct(f'libm.{name}.{m}', sum(1 for r in ok if name in r['modes'][str(m)].get('libm', {})),
                             len(ok)))
        rows.append(row)
    out.append(table(['libm', 'Class'] + [f'Mode {m}' for m in SEM_MODES], rows))
    out.append(f'\n## NaN-payload evidence (G4 observed; {LOWER})\n')
    rows_ = [g for g in inv.gaps if g['kind'] == 'nan-observed']
    triples = sum(len(g['input_sets']) for g in rows_)
    out.append(f'Output words that are NaNs in both the instrumented and the reference build but '
               f'differ between them (`inventory/db/m5b_nan_only.jsonl`): '
               f'{S.pct("nan.triples", triples, len(ar) * 8 * SETS)} (entry, mode, input set) '
               f'triples, {S.pct("nan.pairs", len(rows_), len(ar) * 8)} (entry, mode) pairs, '
               f'{S.pct("nan.entries", len({g["entry"] for g in rows_}), len(ar))} entries. The '
               f'result depends on the compiled code (operand order of host SSE operations).\n')
    by_mode = collections.Counter()
    for g in rows_:
        by_mode[g['mode']] += len(g['input_sets'])
    out.append(table(['Mode', 'Triples'], [[m, S.pct(f'nan.mode{m}', c, triples)]
                                           for m, c in sorted(by_mode.items())]))
    per = collections.defaultdict(list)
    for g in rows_:
        per[g['entry']].append(g['mode'])
    out.append('\nEntries (modes): ' + ', '.join(f'{code(e)} ({",".join(map(str, ms))})'
                                                 for e, ms in sorted(per.items())) + '\n')
    out.append(spec_sites(inv, S))
    out.append(nan_freedom_section(inv, S))
    out.append('## Correctly rounded libm (modelable notes)\n')
    notes = [g for g in inv.gaps if g.get('kind') == 'modelable']
    out.append(table(['Function', 'Static closures', 'Dynamic entries'],
                     [[code(g['function']), S.pct(f'cr.{g["function"]}.static', g['static_entries'], n),
                       S.pct(f'cr.{g["function"]}.dyn', g['dynamic_entries'], len(ar))] for g in notes]))
    out.append('')
    return '\n'.join(out)


def short_name(f):
    """Qualified function name without return type and parameters, with its definition line."""
    head = f['demangled'].replace('(anonymous namespace)', '(anon)')
    depth, cut = 0, len(head)
    for i, ch in enumerate(head):
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth -= 1
        elif ch == '(' and depth == 0 and not head.startswith('(anon)', i):
            cut = i
            break
    head = re.sub(r'^\w[\w:]*\s+(?=\S*::)', '', head[:cut])
    return f'{head}:{f["defined_line"]}'


def spec_sites(inv, S):
    """SPEC 10 G4 cited sites: the M5 functions whose definition starts last at or before each cited
    line, and the (entry, mode) pairs whose dynamic closure executes one of them."""
    g4 = [g for g in inv.gaps if g.get('id') == 'G4'][0]
    sites = re.findall(r'`(src/[^`:]+):([0-9,\- ]+)`', g4['where'])
    out = [f'## SPEC 10 G4 sites and their rows ({LOWER})\n',
           f'Sites cited in `docs/SPEC.md` G4 ({code(g4["source"])}).\n']
    kinds = collections.defaultdict(set)
    for g in inv.gaps:
        if g.get('gap') == 'G4' and g.get('entry'):
            kinds[(g['entry'], g['mode'])].add(g['kind'])
    rows = []
    for path_, lines in sites:
        file = 'lib/arith/' + path_
        starts = [int(x.split('-')[0]) for x in lines.replace(' ', '').split(',') if x]
        fns = [f for f in inv.functions if f['defined_file'] == file]
        ids = set()
        for line in starts:
            before = [f for f in fns if f['defined_line'] <= line]
            if before:
                top = max(f['defined_line'] for f in before)
                ids |= {f['id'] for f in before if f['defined_line'] == top}
        pairs = [(e, m) for (e, m), d in inv.dyn.items() if m in SEM_MODES and ids & set(d['functions'])]
        p7 = [(e, m) for e, m in pairs if m == 7]
        names = sorted({short_name(inv.functions[i]) for i in ids})
        rows.append([code(f'{path_}:{lines}'), ', '.join(code(x) for x in names) or 'none',
                     S.pct(f'site.{path_}.pairs', len(pairs), len(inv.arith) * len(SEM_MODES)),
                     S.pct(f'site.{path_}.mode7', len(p7), len(inv.arith)),
                     S.pct(f'site.{path_}.obs7', sum(1 for x in p7 if 'nan-observed' in kinds[x]), max(len(p7), 1)),
                     S.pct(f'site.{path_}.cand7', sum(1 for x in p7 if 'nan-candidate' in kinds[x]), max(len(p7), 1))])
    out.append(table(['Site', 'Enclosing M5 function(s)', '(entry, mode) pairs executing it',
                      'Mode-7 pairs', 'Mode-7 G4 observed', 'Mode-7 G4 candidate'], rows))
    sadd = inv.by.get('rj_arith_s_add_f32_gfx1250')
    if sadd:
        m7 = sadd['modes']['7']
        out.append(f'\n`rj_arith_s_add_f32_gfx1250` (the gfx1250 `s_add_f32` compatibility site): mode 7 '
                   f'gaps {m7.get("gaps", [])}, G4 kinds {m7.get("g4", [])}, host FP ops '
                   f'{sorted(m7.get("host_fp_ops", {}))}.\n')
    return '\n'.join(out) + '\n'


def gfx1250_coverage_report(inv, S):
    out = [header(inv), '# gfx1250 coverage report\n']
    cov, n = inv.cov, len(inv.cov)
    gfx = {g['instruction']: g for g in inv.gfx}
    base = sum(1 for g in inv.gfx if g['in_base_xml'])
    out.append(f'Instructions: {S.pct("base", base, n)} in `amdgpu_isa_cdna5.xml`, '
               f'{S.pct("delta", sum(g["gfx1251_delta_only"] for g in inv.gfx), n)} from the gfx1251 '
               f'delta, {S.pct("injected", sum(g["parser_injected"] for g in inv.gfx), n)} injected by '
               f'the amdisa parser.\n')
    out.append('## Final classification\n')
    cls = collections.Counter(c['class_final'] for c in cov)
    out.append(table(['class_final', 'Instructions'],
                     [[c, S.pct(f'class.{c}', k, n)] for c, k in cls.most_common()]))
    rj = [c for c in cov if c['class_final'].startswith('rj-arith/')]
    vm = [c for c in cov if c['class_final'] == 'vm-arith']
    alu = [c for c in cov if c['functional_group'] in ('SALU', 'VALU')]
    alu_rj = [c for c in alu if c['class_final'].startswith('rj-arith/')]
    alu_vm = [c for c in alu if c['class_final'] == 'vm-arith']
    out.append('\n## Coverage\n')
    out.append(f'- Total ISA coverage (instructions computed through rj-arith / all instructions): '
               f'{S.pct("isa_coverage", len(rj), n)}\n'
               f'- Arithmetic coverage (rj-arith / rj-arith + vm-arith): '
               f'{S.pct("arith_coverage", len(rj), len(rj) + len(vm))}\n'
               f'- SALU+VALU arithmetic coverage: {S.pct("alu_arith_coverage", len(alu_rj), len(alu_rj) + len(alu_vm))}; '
               f'SALU+VALU instructions reaching rj-arith {S.pct("alu_rj", len(alu_rj), len(alu))}\n'
               f'- Exact (strict supported, VM does not refuse it) among rj-arith: '
               f'{S.pct("exact_of_rj", cls["rj-arith/exact"], len(rj))}\n'
               f'- Flag `shared` (reaches an entry without `_gfx1250`): '
               f'{S.pct("shared", sum(c["flags"]["shared"] for c in rj), len(rj))} of rj-arith\n'
               f'- Flag `vm_partial` (VM aspect other than operand decoding): '
               f'{S.pct("vm_partial", sum(c["flags"]["vm_partial"] for c in rj), len(rj))} of rj-arith\n'
               f'- Instructions whose entries are reached only through shared helpers: '
               f'{S.pct("helpers_only", sum(1 for c in rj if c["entries"] and set(c["entries"]) == set(c["entries_via_helpers_only"])), len(rj))}\n'
               f'- Flag `host_ieee_mode7` (a reachable entry performs host FP arithmetic in mode 7: '
               f'IEEE-modelable value, binary-dependent NaN payload; G4 candidate; {LOWER}): '
               f'{S.pct("host_ieee_mode7", sum(c["flags"]["host_ieee_mode7"] for c in rj), len(rj))} of '
               f'rj-arith, of them classed exact '
               f'{S.pct("host_ieee_mode7_exact", sum(1 for c in rj if c["flags"]["host_ieee_mode7"] and c["class_final"] == "rj-arith/exact"), max(1, sum(c["flags"]["host_ieee_mode7"] for c in rj)))}; '
               f'with a mode-7 candidate row that NaN freedom does not cover (flag `host_ieee_mode7_open`) '
               f'{S.pct("host_ieee_mode7_open", sum(c["flags"]["host_ieee_mode7_open"] for c in rj), max(1, sum(c["flags"]["host_ieee_mode7"] for c in rj)))}, '
               f'all such rows covered '
               f'{S.pct("host_ieee_mode7_covered", sum(1 for c in rj if c["flags"]["host_ieee_mode7"] and not c["flags"]["host_ieee_mode7_open"]), max(1, sum(c["flags"]["host_ieee_mode7"] for c in rj)))}\n\n'
               f'`rj-arith/host-dependent` means a reachable entry has a mode-7 row of G1, G2 or G3 '
               f'(non-correctly-rounded libm) or G4 observed (binary-dependent NaN payload seen in '
               f'M5b) that NaN freedom (SPEC 3) does not cover; G4 candidates only set the flag '
               f'above. Both are a {LOWER}. Instructions whose mode-7 G4 observed rows are covered: '
               f'{S.pct("g4_free7", sum(1 for c in rj if "covered by NaN freedom" in c["reason"]), len(rj))} '
               f'of rj-arith (named in their reason).\n')
    out.append('## By encoding family (M7)\n')
    fams = sorted({c['family'] or '(none)' for c in cov})
    classes = [c for c, _ in cls.most_common()]
    rows = []
    for f in fams:
        cs = [c for c in cov if (c['family'] or '(none)') == f]
        cc = collections.Counter(c['class_final'] for c in cs)
        rows.append([f, S.pct(f'fam.{f}', len(cs), n)]
                    + [S.pct(f'fam.{f}.{k}', cc[k], len(cs)) if cc[k] else '-' for k in classes])
    out.append(table(['Family', 'Instructions'] + classes, rows))
    out.append('\n## By functional group\n')
    groups = sorted({c['functional_group'] or '(none)' for c in cov})
    rows = []
    for g in groups:
        cs = [c for c in cov if (c['functional_group'] or '(none)') == g]
        cc = collections.Counter(c['class_final'] for c in cs)
        rows.append([g, S.pct(f'grp.{g}', len(cs), n)]
                    + [S.pct(f'grp.{g}.{k}', cc[k], len(cs)) if cc[k] else '-' for k in classes])
    out.append(table(['Group', 'Instructions'] + classes, rows))
    out.append('\n## Reached entry points\n')
    reach = inv.reach
    ar = len(inv.arith)
    sfx = collections.Counter(inv.by[e]['arch_suffix'] or '(none)' for e in reach)
    out.append(f'Wave32 entries reached (`rj_wave32_reachable`): {S.pct("reach", len(reach), ar)} of '
               f'the arithmetic entries.\n')
    out.append(table(['Suffix', 'Entries'], [[s, S.pct(f'reach_sfx.{s}', c, len(reach))]
                                             for s, c in sfx.most_common()]))
    fam = collections.Counter(inv.by[e]['family'] for e in reach)
    rows = []
    for f, c in fam.most_common():
        es = [e for e in reach if inv.by[e]['family'] == f]
        host = sum(1 for e in es if inv.by[e]['closure']['host_fp'] or inv.by[e]['closure']['libm_shipped'])
        rows.append([f, S.pct(f'reach_fam.{f}', c, len(reach)), S.pct(f'reach_fam_host.{f}', host, c)])
    out.append('\n' + table(['Family', 'Entries', 'Static closure with host FP or libm'], rows))
    out.append('\nQualification tier of the reached entries:\n')
    rows = []
    tiers = [t for t in TIERS if t != 'isa-identity']
    for m in SEM_MODES[1:]:
        t = collections.Counter(inv.by[e]['modes'][str(m)]['qualification']['tier'] for e in reach)
        rows.append([m] + [S.pct(f'reach_tier.{m}.{x}', t[x], len(reach)) for x in tiers])
    out.append(table(['Mode'] + tiers, rows))
    out.append('\nMode 0 is `loose` for every entry by rule.\n')
    out.append('\n## rj-arith instructions not exact\n')
    for k in ('rj-arith/host-dependent', 'rj-arith/compat-only'):
        cs = [c for c in cov if c['class_final'] == k]
        out.append(f'### {k}\n')
        out.append(table(['Instruction', 'Entries', 'Reason'],
                         [[c['instruction'], ' '.join(code(e) for e in c['entries']), c['reason']]
                          for c in cs]))
        out.append('')
    out.append('## VM-side arithmetic (class vm-arith)\n')
    out.append(table(['Instruction', 'Group', 'Aspects', 'Reason'],
                     [[c['instruction'], c['functional_group'] or '', ' '.join(c['vm_partial_aspects']),
                       gfx[c['instruction']]['class_reason']] for c in vm]))
    out.append('\nThe per-instruction table is `inventory/views/gfx1250_instruction_mapping.csv`.\n')
    return '\n'.join(out)


def semantic_gap_report(inv, S):
    out = [header(inv), '# Semantic gap report\n']
    static = [g for g in inv.gaps if g['kind'] == 'gap']
    gen = [g for g in inv.gaps if g.get('entry')]
    ar = len(inv.arith)
    pairs = ar * len(SEM_MODES)
    out.append('Gaps G1-G6 come from `docs/SPEC.md` section 10. Generated rows are (entry, mode) '
               'pairs whose M5b dynamic closure calls a non-correctly-rounded libm function (G1-G3, '
               'kind `libm-noncr`), whose outputs differed only in NaN words between two builds '
               '(G4, kind `nan-observed`) or that perform host FP arithmetic (G4, kind '
               f'`nan-candidate`: IEEE-modelable value, binary-dependent NaN payload). All are a {LOWER}.\n')
    rows = []
    for g in static:
        es = {x['entry'] for x in gen if x['gap'] == g['id']}
        gid = g['id']
        kinds = ', '.join(f'{k} {S.pct(f"{gid}.kind.{k}", v, pairs)}'
                          for k, v in g.get('generated_by_kind', {}).items()) or '-'
        rows.append([g['id'], g['title'], kinds, S.pct(f'{g["id"]}.entries', len(es), ar),
                     g.get('decision', {}).get('text', '') if g.get('decision') else '',
                     code(g['source'])])
    out.append(table(['Gap', 'Title', '(entry, mode) rows by kind', 'Entries', 'Decision', 'Source'], rows))
    g3_7 = [x for x in gen if x['gap'] == 'G3' and x['mode'] == 7]
    if not g3_7:
        out.append('\n**Note:** the data has no mode-7 G3 rows: no dynamic closure calls `exp2f` or '
                   '`log2f` in Compatibility (they occur in modes 0 and 1 only). SPEC 10 G3 names '
                   'gfx1250 pseudo-scalar `S_EXP/S_LOG_F32` in Compatibility; that text is to be '
                   'updated in the next task (default controls only, so this is a lower bound).\n')
    out.append('')
    reach = set(inv.reach)
    for g in static:
        out.append(f'## {g["id"]}: {g["title"]}\n')
        out.append(f'- Where: {g["where"]}\n- Affects: {g["affects"]}\n'
                   f'- Resolution path: {g["resolution_path"]}\n'
                   + (f'- Decision: {g["decision"]["text"]} ({code(g["decision"]["source"])})\n'
                      if g.get('decision') else '')
                   + (f'- Reference glibc: {g["glibc"]}\n' if g.get('glibc') else ''))
        for kind in sorted({x['kind'] for x in gen if x['gap'] == g['id']}):
            rows_ = [x for x in gen if x['gap'] == g['id'] and x['kind'] == kind]
            bm = collections.Counter(x['mode'] for x in rows_)
            out.append(f'### {g["id"]} {kind}\n')
            out.append(table(['Mode', 'Rows'], [[m, S.pct(f'{g["id"]}.{kind}.mode{m}', bm[m], len(rows_))]
                                                for m in sorted(bm)]))
            per = collections.defaultdict(list)
            for x in rows_:
                per[x['entry']].append(f'{x["mode"]}' + (f' {x["function"]}' if x.get('function') else ''))
            inr = {e: v for e, v in per.items() if e in reach}
            if kind == 'nan-candidate':
                gid = g['id']
                out.append(f'\ngfx1250-reachable entries: {S.pct(f"{gid}.{kind}.reach", len(inr), len(reach))} '
                           f'(listed in `inventory/db/gaps.jsonl`); other entries '
                           f'{S.pct(f"{gid}.{kind}.other", len(per) - len(inr), ar - len(reach))}.\n')
                continue
            out.append('\ngfx1250-reachable entries: '
                       + (', '.join(f'{code(e)} ({"; ".join(v)})' for e, v in sorted(inr.items())) or 'none') + '\n')
            out.append('Other entries: '
                       + (', '.join(f'{code(e)} ({"; ".join(v)})' for e, v in sorted(per.items())
                                    if e not in reach) or 'none') + '\n')
        if g['id'] == 'G4':
            out.append(g4_open_section(inv, S))
            out.append(u4_section(inv, S))
        if not any(x['gap'] == g['id'] for x in gen):
            out.append('No generated rows.\n')
    out.append('## Modelable libm uses (not gaps)\n')
    notes = [g for g in inv.gaps if g['kind'] == 'modelable']
    out.append(table(['Function', 'Static closures', 'Dynamic entries', 'Note'],
                     [[code(g['function']), S.pct(f'note.{g["function"]}.static', g['static_entries'], len(inv.mapping)),
                       S.pct(f'note.{g["function"]}.dyn', g['dynamic_entries'], ar), g['note']]
                      for g in notes]))
    out.append('')
    return '\n'.join(out)


def g4_open_section(inv, S):
    """G4 rows covered by NaN freedom, verified against the oracle, and the open rows
    (NaN-input verification work)."""
    out = ['### G4 and NaN freedom (SPEC 3)\n',
           'A G4 row is covered when its (entry, mode) is NaN-free for its calls: `nan_freedom` '
           'loose, or per-call with mode 2 rejecting every input set of a nan-observed row. Open '
           'rows are on bit-exact paths (none) or undecided (unknown; per-call candidate rows).\n']
    out.append(g4_coverage_table(inv, S, 'G4.free'))
    out.append('\n#### G4 rows verified against the oracle (pinned build)\n')
    out.append('`oracle_verified` of the nan-candidate rows of modes 2 and 3 (bit-exact, '
               '`nan_freedom` none), copied from `inventory/g4_verification.json` '
               '(`tools/g4_verification.py`, checked by `scripts/ci.sh`). A row is verified when '
               'every oracle record of its entry replays through the Lean mirror '
               '(`scripts/run_vectors.sh`; notTranslated only in decided gaps of other modes) and '
               'its rc-0 records of the mode exercise NaN inputs: two distinct NaNs in one element '
               'position when the entry has two or more floating-point inputs (basis nan-pair; '
               'the oracle generator\'s `nan_pair` category), a NaN in its one floating-point '
               'input (nan-input), or, without a floating-point input, no written NaN '
               '(no-fp-input). The NaN the pinned binary selects is then the one the Lean kernel '
               'computes, for this build: a re-pin re-verifies (SPEC 10 G4, "re-probed on every '
               're-pin").\n')
    rows = []
    for m in SEM_MODES:
        rs = [g for g in g4_rows(inv) if g['mode'] == m and 'oracle_verified' in g]
        if not rs:
            continue
        c = collections.Counter(g['oracle_basis'] for g in rs if g4_verified(g))
        rows.append([m, len(rs)]
                    + [S.pct(f'G4.ver.m{m}.{b}', c[b], len(rs))
                       for b in ('nan-pair', 'nan-input', 'no-fp-input')]
                    + [S.pct(f'G4.ver.m{m}.unverified', len(rs) - sum(c.values()), len(rs))])
    out.append(table(['Mode', 'Rows', 'Verified nan-pair', 'Verified nan-input',
                      'Verified no-fp-input', 'Not verified'], rows) if rows else
               'No row: `inventory/g4_verification.json` is absent.\n')
    g4 = [g for g in g4_rows(inv) if not g['covered_by_nan_freedom'] and not g4_verified(g)]
    out.append('\n#### Open G4 rows (NaN-input verification work)\n')
    out.append('Host FP arithmetic on paths whose NaN bits are constrained: each open row needs its '
               'NaN results verified against the oracle (SPEC 10 G4).\n')
    rows = []
    for m in SEM_MODES:
        rs = [g for g in g4 if g['mode'] == m]
        if not rs:
            continue
        c = collections.Counter((g['kind'], g['nan_freedom']) for g in rs)
        rows.append([m, len(rs)] + [', '.join(f'{f} {c[(k, f)]}' for f in FREEDOM if c[(k, f)]) or '-'
                                     for k in G4_KINDS])
    out.append(table(['Mode', 'Open rows', 'nan-observed by nan_freedom',
                      'nan-candidate by nan_freedom'], rows))
    obs = [g for g in g4 if g['kind'] == 'nan-observed']
    out.append('\nOpen nan-observed rows: '
               + (', '.join(f'{code(g["entry"])} ({g["mode"]})' for g in obs) or 'none') + '\n')
    reach = set(inv.reach)
    for m in SEM_MODES:
        es = sorted(g['entry'] for g in g4 if g['mode'] == m and g['kind'] == 'nan-candidate'
                    and g['entry'] in reach)
        if es:
            out.append(f'Open mode-{m} nan-candidate rows of gfx1250-reachable entries ({len(es)}): '
                       + ', '.join(code(e) for e in es) + '\n')
    return '\n'.join(out) + '\n'


def u4_section(inv, S):
    """Finding U4 evidence: entries whose upstream text promises Compatibility NaN behaviour
    (mode 7 nan_freedom_rule upstream-nan-priority) while M5b or V1 shows NaN-only differences."""
    nan7 = {g['entry']: len(g['input_sets']) for g in inv.gaps
            if g.get('kind') == 'nan-observed' and g['mode'] == 7}
    v1 = (inv.manifest or {}).get('nan_only_calls_by_entry', {})
    promised = [r for r in inv.arith
                if r['modes']['7'].get('nan_freedom_rule') == 'upstream-nan-priority']
    rows = []
    for r in promised:
        e = r['entry']
        m5b, calls = nan7.get(e, 0), v1.get(e, {}).get('7', 0)
        if m5b or calls:
            cites = sorted({x['at'].replace(f'{build_mapping.ARITH_REL}/', '')
                            for x in r['modes']['7']['nan_freedom_evidence']})
            rows.append([code(e), ', '.join(code(c) for c in cites),
                         S.pct(f'u4.{e}.m5b', m5b, SETS), calls])
    out = ['### Upstream finding U4: Compatibility NaN promises contradicted by the data\n',
           'Entries whose upstream header or source comment promises Compatibility NaN behaviour '
           f'({S.pct("u4.promised", len(promised), len(inv.arith))} arithmetic entries; mode 7 '
           '`nan_freedom` none, rule `upstream-nan-priority`) but whose mode-7 results differ only '
           'in NaN bits between the instrumented and reference builds (M5b input sets, G4 observed) '
           'or between the test\'s CPU level and CPU level 0 (V1 `nan_only_calls_by_entry`, mode-7 '
           f'calls). Per SPEC 3 these NaN bits stay constrained and the rows stay open ({LOWER}).\n']
    out.append(table(['Entry', 'Promise', 'M5b NaN-only input sets', 'V1 NaN-only mode-7 calls'], rows)
               if rows else 'None.')
    return '\n'.join(out) + '\n'


def qualification_report(inv, S):
    out = [header(inv), '# Qualification report\n']
    ar, n = inv.arith, len(inv.arith)
    out.append('Tiers per (entry, mode) by the rules in the `tools/build_mapping.py` docstring: '
               '`rejected` from the probe; `loose` for mode 0, for mode 1 when no exact mode succeeds '
               'and its outputs equal mode 0 on every input set, and for mode 7 when its probe match '
               'set contains 0 and no exact mode; otherwise the tier of the header-contract and '
               'COVERAGE.md clauses that name the entry, its mnemonic and architecture, or its family '
               'and architecture (mode 3 only from sentences about FP status); conflicting or missing '
               'evidence gives `unknown`. Mode 0 is `loose` for every entry by rule.\n')
    out.append('## Per mode\n')
    tiers = [t for t in TIERS if t != 'isa-identity']
    rows = []
    for m in SEM_MODES[1:]:
        t = collections.Counter(r['modes'][str(m)]['qualification']['tier'] for r in ar)
        rows.append([m] + [S.pct(f'mode{m}.{x}', t[x], n) for x in tiers])
    res = collections.Counter(r['reserved_modes'].get('tier', 'mixed') for r in ar)
    rows.append(['4-6'] + [S.pct(f'mode456.{x}', res[x], n) for x in tiers])
    out.append(table(['Mode'] + tiers, rows))
    out.append('\n## Per architecture suffix\n')
    sfx = sorted({r['arch_suffix'] or '(none)' for r in ar})
    for m in SEM_MODES[1:]:
        out.append(f'### Mode {m}\n')
        rows = []
        for x in sfx:
            rs = [r for r in ar if (r['arch_suffix'] or '(none)') == x]
            t = collections.Counter(r['modes'][str(m)]['qualification']['tier'] for r in rs)
            rows.append([x, S.pct(f'sfx.{m}.{x}', len(rs), n)]
                        + [S.pct(f'sfx.{m}.{x}.{y}', t[y], len(rs)) for y in tiers])
        out.append(table(['Suffix', 'Entries'] + tiers, rows))
        out.append('')
    out.append('## ISA identity\n')
    out.append('`isa-identity` is not assigned per entry: a tier belongs to an entry, and the upstream '
               'identity statements describe instructions of one architecture (gfx1150/gfx1151) that '
               'reuse another architecture\'s unsuffixed entries. They apply per (entry, architecture) '
               'pair: to the unsuffixed entries when reached from gfx1150, which the database does not '
               'join (only gfx1250 bindings were joined). The COVERAGE.md clauses with an identity '
               'statement, and the entries whose text search matched them (recorded as '
               '`qualification_text.isa_identity_at`, never as a tier):\n')
    matched = collections.Counter(a for r in ar for a in r['qualification_text'].get('isa_identity_at', []))
    seen = set()
    rows = []
    for at, sentence, clause, tier, _, _ in inv.text.coverage:
        if tier == 'isa-identity' and (at, sentence) not in seen:
            seen.add((at, sentence))
            rows.append([code(at.split('/')[-1]), sentence.replace('|', '/'),
                         S.pct(f'isa.{at}', matched[at], n)])
    out.append(table(['Source', 'Sentence', 'Entries matched'], rows))
    out.append('\n## Feature-scoped and device-mismatched capture statements\n')
    out.append('A capture statement whose subject is a modifier or feature (OMOD, CLAMP, SDWA, DPP, '
               'NaN priority, ...) or that qualifies results "with active/effective <feature>" '
               'documents that feature, not the operation: it is recorded in '
               '`qualification_text.feature_scope_at` and never sets the tier. A capture statement '
               'whose devices are all of another architecture (e.g. W7900, an RDNA3 card, for a '
               '`_gfx12` entry) is dropped and recorded in `device_mismatch_at`.\n')
    for key, title in (('feature_scope_at', 'Feature-scoped'), ('device_mismatch_at', 'Device mismatch')):
        cnt = collections.Counter(a for r in ar for a in r['qualification_text'].get(key, []))
        quotes = {}
        for at in cnt:
            path_, line = at.rsplit(':', 1)
            quotes[at] = next((sent for a, sent in inv.text_sentences(path_) if a == at), 'unknown')
        out.append(f'{title}:\n')
        out.append(table(['Source', 'Entries', 'Sentence'],
                         [[code(a.split('/')[-1]), S.pct(f'{key}.{a}', c, n), quotes[a].replace('|', '/')]
                          for a, c in sorted(cnt.items())]) if cnt else 'none')
        out.append('')
    out.append('\n## hw-captured evidence\n')
    out.append('Every distinct sentence that gives an entry the `hw-captured` text tier, with the '
               'match kind and the number of entries:\n')
    ev = collections.Counter()
    for r in ar:
        q = r['qualification_text']
        if q['tier'] == 'hw-captured':
            for x in q['evidence']:
                ev[(x['at'], x['match'], x['quote'])] += 1
    hw = sum(1 for r in ar if r['qualification_text']['tier'] == 'hw-captured')
    out.append(table(['Source', 'Match', 'Entries', 'Sentence'],
                     [[code(a.split('/')[-1]), k, S.pct(f'hw.{a}.{k}', c, hw), q.replace('|', '/')]
                      for (a, k, q), c in sorted(ev.items(), key=lambda kv: (kv[0][0].split(':')[0],
                                                                           int(kv[0][0].split(':')[1])))]))
    out.append('\n## Text evidence\n')
    kinds = collections.Counter(x['match'] for r in ar for x in r['qualification_text']['evidence'])
    total = sum(kinds.values())
    out.append(table(['Match kind', 'Evidence clauses'],
                     [[k, S.pct(f'match.{k}', c, total)] for k, c in kinds.most_common()]))
    text = collections.Counter(r['qualification_text']['tier'] for r in ar)
    status = collections.Counter(r['qualification_text']['status_tier'] for r in ar)
    out.append('\n' + table(['Entry-level text tier', 'Entries', 'Status-only (mode 3) text tier'],
                            [[t, S.pct(f'text.{t}', text[t], n), S.pct(f'status.{t}', status[t], n)]
                             for t in TIERS if text[t] or status[t]]))
    amb = [r for r in ar if r['qualification_text'].get('ambiguous')]
    out.append(f'\n## Ambiguous matches\n\nEntries whose applicable clauses disagree (tier '
               f'`unknown`): {S.pct("ambiguous", len(amb), n)}.\n')
    for r in amb:
        out.append(f'- {code(r["entry"])}: ' + '; '.join(
            f'{x["tier"]} ({x["match"]}, {code(x["at"])})' for x in r['qualification_text']['ambiguous']))
    unloc = [r for r in ar if r['qualification_text'].get('contract')]
    out.append(f'\nContracts not located in the header: {S.pct("unlocated", len(unloc), n)}.\n')
    return '\n'.join(out)


def batch_groups(inv):
    """Batch name -> semantic_mapping records of its candidates (module docstring)."""
    def ok_modes(r):
        return [str(m) for m in SEM_MODES if r['modes'][str(m)]['any_success']]

    def fp_typed(r):
        return bool(set(r['mnemonic'].split('_')) & FP_TYPES)
    groups = {'Batch 1': [], 'Batch 1b': [], 'Batch 2 selection candidates': [],
              'Other fcmp-only': []}
    for e in inv.reach:
        r = inv.by[e]
        modes = ok_modes(r)
        if not modes or any(r['modes'][m].get('libm') for m in modes):
            continue
        ops = set().union(*(set(r['modes'][m].get('host_fp_ops', {})) for m in modes))
        if not ops:
            groups['Batch 1b' if fp_typed(r) else 'Batch 1'].append(r)
        elif ops == {'fcmp'}:
            sel = SELECTION.search(r['mnemonic']) and fp_typed(r)
            groups['Batch 2 selection candidates' if sel else 'Other fcmp-only'].append(r)
    return groups


def batch_candidates(inv, S):
    out = [header(inv), '# Batch candidates\n']
    reach = inv.reach
    groups = batch_groups(inv)
    out.append(f'Candidates among the gfx1250-reachable wave32 entries (M7 `rj_wave32_reachable`), '
               f'from the M5b dynamic closures of every mode with an rc-0 input set ({LOWER}):\n\n'
               '- Batch 1: no host FP operation and no libm call, integer/bit/lane mnemonic (no FP '
               'element type in the mnemonic).\n'
               '- Batch 1b: the same condition, FP-typed mnemonic (FP compares/class, integer-coded '
               'conversions and selections).\n'
               '- Batch 2 selection candidates: FP min/max/med3/minimum/maximum whose only host FP '
               'operation is `fcmp`, no libm call.\n'
               '- Other fcmp-only: the remaining entries whose only host FP operation is `fcmp`.\n')
    rows = []
    for name, g in groups.items():
        rows.append([name, S.pct(f'{name}.size', len(g), len(reach)),
                     S.pct(f'{name}.strict', sum(1 for r in g if r['modes']['2']['support'] == 'ok'),
                           max(len(g), 1)),
                     S.pct(f'{name}.exhaustive', sum(1 for r in g if r['verification']['exhaustive_candidate']),
                           max(len(g), 1))])
    out.append(table(['Set', 'Entries', 'Mode 2 supported (default controls)',
                      'Exhaustive candidates'], rows))
    for name, g in groups.items():
        if not g:
            continue
        out.append(f'\n## {name}\n')
        res = collections.Counter(r['modes']['7']['compat']['probe'] for r in g)
        strict = collections.Counter(r['modes']['2']['support'] for r in g)
        out.append(table(['Mode 7 resolution (probe)', 'Entries'],
                         [[k, S.pct(f'{name}.m7.{k}', c, len(g))] for k, c in res.most_common()]))
        out.append('\n' + table(['Mode 2 support', 'Entries'],
                                [[k, S.pct(f'{name}.m2.{k}', c, len(g))] for k, c in strict.most_common()]))
        fam = collections.Counter(r['family'] for r in g)
        out.append('\n' + table(['Family', 'Entries'], [[f, S.pct(f'{name}.fam.{f}', c, len(g))]
                                                        for f, c in fam.most_common()]))
        by = collections.defaultdict(list)
        for r in g:
            f = r['forwards_to']
            by[(r['family'], f['kind'] or 'null', f['name'] or '(inline)')].append(r)
        rows = [[fam_, kind, code(t), S.pct(f'{name}.grp.{fam_}.{kind}.{t}', len(rs), len(g)),
                 S.pct(f'{name}.grp.{fam_}.{kind}.{t}.strict',
                       sum(1 for r in rs if r['modes']['2']['support'] == 'ok'), len(rs)),
                 ' '.join(code(r['entry']) for r in sorted(rs, key=lambda r: r['entry']))]
                for (fam_, kind, t), rs in sorted(by.items())]
        out.append('\n' + table(['Family', 'Forward kind', 'Target', 'Entries', 'Mode 2 supported',
                                 'Entry points'], rows))
    out.append('\n## Exhaustive candidates (all entries)\n')
    ex = [r for r in inv.arith if r['verification']['exhaustive_candidate']]
    bits = collections.Counter(r['verification']['exhaustive_bits'] for r in ex)
    out.append('Per-lane input bits from the M8 read extents of every input operand and every read '
               'output (rule in the `tools/build_mapping.py` docstring); at most 24 bits.\n')
    out.append(f'Candidates: {S.pct("exhaustive", len(ex), len(inv.arith))}; gfx1250-reachable: '
               f'{S.pct("exhaustive.reach", sum(1 for r in ex if r["entry"] in set(reach)), len(reach))}.\n')
    out.append(table(['Bits', 'Entries'], [[b, S.pct(f'exh.bits.{b}', c, len(ex))]
                                           for b, c in sorted(bits.items())]))
    fam = collections.Counter(r['family'] for r in ex)
    out.append('\n' + table(['Family', 'Entries'], [[f, S.pct(f'exh.fam.{f}', c, len(ex))]
                                                    for f, c in fam.most_common()]))
    out.append('')
    return '\n'.join(out)


LEAN_STATUSES = ('passing', 'partial', 'failing', 'not-started')


def translation_progress(inv, S):
    out = [header(inv), '# Translation progress\n']
    spath = os.path.join(os.path.dirname(inv.db), 'lean_status.json')
    status = load_json(spath) if os.path.exists(spath) else None
    out.append('Lean status of every arithmetic entry: `lean.status` of `semantic_mapping.jsonl`, '
               'copied from `inventory/lean_status.json` (`tools/lean_status.py`). An entry is '
               '*passing* when its mirror is registered in `rjtest` and every replayed upstream (V1) '
               'and oracle vector passes, *partial* when its only notTranslated vectors lie in decided '
               'gaps (SPEC section 11, decision 3: G1/G3 entry-mode pairs) and the reference '
               'accepted them (out.rc 0), *failing* when a vector '
               'fails or is notTranslated otherwise, or no vector was replayed, and *not-started* '
               'without a registered mirror. Vectors are replayed by `scripts/run_vectors.sh`.' +
               ('' if status else ' `inventory/lean_status.json` is absent: every entry is '
                'not-started.') + '\n')
    arith = inv.arith

    def row(name, label, recs):
        c = collections.Counter(r['lean']['status'] for r in recs)
        assert set(c) <= set(LEAN_STATUSES), c
        return [label, f'{len(recs):,}'] + [S.pct(f'{name}.{s}', c[s], len(recs)) for s in LEAN_STATUSES]
    head = ['Set', 'Entries'] + list(LEAN_STATUSES)
    out.append(table(head, [row('all', 'All arithmetic entries', arith)]))
    util = [r for r in inv.mapping if r['utility']]
    out.append(f'\nThe {len(util)} utility entries have no `int f(uint64_t flags, ...)` contract, so '
               'no mirror and no vectors; their `lean.status` is utility and they are not counted '
               'above: ' + ', '.join(
                   f'{code(r["entry"])} (' + (f'kernel {code(r["lean"]["kernel"])}'
                                              if 'kernel' in r['lean'] else 'no kernel') + ')'
                   for r in util) + '.')
    out.append('\n## By family\n')
    fams = sorted({r['family'] for r in arith})
    out.append(table(['Family', 'Entries'] + list(LEAN_STATUSES),
                     [row(f'fam.{f}', f, [r for r in arith if r['family'] == f]) for f in fams]))
    out.append('\n## By batch\n')
    out.append('Batches as defined in `reports/batch_candidates.md` (gfx1250-reachable wave32 '
               'entries); the last row is every gfx1250-reachable entry.\n')
    groups = batch_groups(inv)
    rows = [row(f'batch.{n}', n, g) for n, g in groups.items() if g]
    rows.append(row('batch.reach', 'All gfx1250-reachable', [inv.by[e] for e in inv.reach]))
    out.append(table(['Batch', 'Entries'] + list(LEAN_STATUSES), rows))
    if status:
        reg = [r for r in arith if status['entries'].get(r['entry'], {}).get('registered')]
        out.append('\n## Vectors of registered entries\n')
        out.append(f'Registered mirrors: {S.pct("registered", len(reg), len(arith))}.\n')
        rows = []
        for src in ('upstream', 'oracle'):
            counts = [status['entries'][r['entry']].get(src) for r in reg]
            counts = [c for c in counts if c]
            if not counts:
                continue
            total = sum(c['pass'] + c['fail'] + c['notTranslated'] for c in counts)
            rows.append([src, f'{total:,}'] + [
                S.pct(f'vec.{src}.{k}', sum(c[k] for c in counts), max(total, 1))
                for k in ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')])
        if rows:
            out.append(table(['Source', 'Vectors', 'Pass', 'Fail', 'notTranslated',
                              'notTranslated in decided gaps'], rows))
    out.append('')
    return '\n'.join(out)


REPORTS = [('upstream_source_audit', upstream_source_audit),
           ('public_api_inventory', public_api_inventory),
           ('scalar_implementation_audit', scalar_implementation_audit),
           ('semantic_dependency_audit', semantic_dependency_audit),
           ('host_dependency_audit', host_dependency_audit),
           ('gfx1250_coverage_report', gfx1250_coverage_report),
           ('semantic_gap_report', semantic_gap_report),
           ('qualification_report', qualification_report),
           ('batch_candidates', batch_candidates),
           ('translation_progress', translation_progress)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=os.path.join(ROOT, 'inventory', 'db'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'reports'))
    args = ap.parse_args()
    inv = Inv(args.db)
    S = Stats()
    os.makedirs(args.out, exist_ok=True)
    for name, fn in REPORTS:
        S.report = name
        text = fn(inv, S)
        with open(os.path.join(args.out, name + '.md'), 'w') as f:
            f.write(text.rstrip('\n') + '\n')
    with open(os.path.join(args.out, 'stats.json'), 'w') as f:
        json.dump({'upstream_commit': inv.commit, 'stats': S.rows}, f, indent=1)
        f.write('\n')
    print(f'{len(REPORTS)} reports, {len(S.rows)} statistics')
    return 0


if __name__ == '__main__':
    sys.exit(main())
