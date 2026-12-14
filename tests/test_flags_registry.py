'''CPU-only: the environment-flag registry is honest (docs/FLAGS.md section 0, bench/w64/flags.py).

1608 names are read through env_int / env_str / env_double / getenv in 2231 places and nothing checks the registry
they are cut from. This test does the three checks that need no GPU and no model:

  1. every read whose default is a literal has a default of the reader's own type
     (env_int('X', 1.5), env_double('X', 1) and env_str('X', 42) are the shapes it refuses);
  2. every flag the registry documents is still read somewhere in the tree (a documented flag that changed name
     or went away fails here, not in a bench run three weeks later);
  3. no read is provably dead (--dead: the value lands in a name nothing reads again) and the number of
     undocumented names does not grow - a new switch documents itself or lowers the count.

    python3 tests/test_flags_registry.py            # ~6 s (one walk of src/)

Run by the Docker test stage's Python list (a one-line addition, docs/TEST-GAPS.md); ctest cannot run it because
it shells out to the parser.
'''
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARSER = os.path.join(ROOT, 'bench', 'w64', 'flags.py')
FLAGS_MD = os.path.join(ROOT, 'docs', 'FLAGS.md')

# the literal kinds each reader accepts (bench/w64/flags.py's `type` column). A default that is an expression
# (pf_round ? pass_rows : 4096, ARU_MAX) is not judged: the parser prints it, it cannot type it.
LITERAL_OK = {
    'int': ('int',),
    'i64': ('int',),
    'u64': ('int',),
    'bool': ('int', 'bool'),
    'double': ('int', 'float'),
    'float': ('int', 'float'),
    'str': ('str', 'nullptr'),
}
# docs/FLAGS.md names its flags by hand; two of them are passed to a helper as a string and are invisible to the
# parser (docs/FLAGS.md section 0 says so). The list is checked both ways: a name that is read directly again must
# leave it, and an exception nobody documents is a failure.
STRING_ONLY = {'FLASH_COMM', 'QE_CORPUS_FILE'}
# counts['undocumented_names'] on 2026-12-14. A new switch either gets a line in docs/FLAGS.md or this is lowered.
UNDOCUMENTED_BASELINE = 1002

fails = 0


def check(cond, what):
    global fails
    if not cond:
        fails += 1
        print('FAIL: ' + what)


def kind(v):
    '''The C++ literal kind of a parsed default, or 'expr' / 'unknown' when it is not a literal.'''
    v = str(v).strip()
    if v in ('', '?', '-'):
        return 'unknown'
    body = v[:-1] if v[-1:] in ('f', 'F') else v
    core = body[1:] if body[:1] in ('-', '+') else body
    if core.isdigit():
        return 'int'
    if core.count('.') == 1 and core.replace('.', '').isdigit():
        return 'float'
    if len(v) >= 2 and v[0] == v[-1] == chr(34):
        return 'str'
    if v in ('nullptr', 'NULL'):
        return 'nullptr'
    if v in ('true', 'false'):
        return 'bool'
    return 'expr'


def index():
    run = subprocess.run([sys.executable, PARSER, '--json'], cwd=ROOT, capture_output=True, text=True, timeout=180)
    check(run.returncode == 0, 'bench/w64/flags.py --json failed: ' + run.stderr[-600:])
    if run.returncode != 0:
        return None
    return json.loads(run.stdout)


def main():
    if not os.path.exists(PARSER):
        print('test_flags_registry: skipped (no bench/w64/flags.py in this tree)')
        return 0
    data = index()
    if data is None:
        return 1
    rows = data['rows']
    counts = data['counts']
    # a self-check of the checker: if kind() stops classifying, the type rule below passes vacuously
    for probe, want in (("1", "int"), ("-3", "int"), ("1.5", "float"), ("0.6f", "float"),
                        (chr(34) + "x" + chr(34), "str"), ("true", "bool"), ("ARU_MAX", "expr"), ("?", "unknown")):
        check(kind(probe) == want, "the checker itself: kind(%r) is %r, not %r" % (probe, kind(probe), want))
    check(len(rows) > 1000, 'the parser found %d sites, the tree has ~2200' % len(rows))

    # 1. every literal default has the reader's type
    for r in rows:
        want = LITERAL_OK.get(r['type'])
        if not want:
            continue  # an unknown reader: the parser could not name it
        k = kind(r['default'])
        if k in ('unknown', 'expr'):
            continue  # no second argument, or an expression: not a literal to judge
        if k == 'bool':
            continue  # true/false converts to 0/1 and is how the parser reports a getenv ternary's else-branch
        check(k in want,
              '%s:%d %s has a %s default %r; the reader takes %s'
              % (r['file'], r['line'], r['name'], k, r['default'], '/'.join(want)))

    # 2. every documented flag is still read
    names = {r['name'] for r in rows}
    text = open(FLAGS_MD, encoding='utf-8').read()
    documented = re.findall(r'^\|\s*`([A-Z][A-Z0-9_]+)`\s*\|', text, re.M)
    check(len(documented) >= 40, 'docs/FLAGS.md tables parsed: %d flags' % len(documented))
    for n in documented:
        if n in STRING_ONLY:
            check(n not in names, '%s is in STRING_ONLY but the parser reads it directly now: drop the exception' % n)
            continue
        check(n in names, 'docs/FLAGS.md documents %s but no src/ file reads it' % n)
    for n in sorted(STRING_ONLY):
        check(n in documented, 'STRING_ONLY names %s, which docs/FLAGS.md does not document' % n)

    # 3. no provably dead read, and the undocumented count only goes down
    check(counts.get('dead_names') == 0, '%s provably dead flag reads (run --dead)' % counts.get('dead_names'))
    und = counts.get('undocumented_names', 0)
    check(und <= UNDOCUMENTED_BASELINE,
          'undocumented names %d > baseline %d: document the new switch in docs/FLAGS.md' % (und, UNDOCUMENTED_BASELINE))

    print('flags: %d sites, %d names, %d documented, %d undocumented, %d dead'
          % (counts['sites'], counts['names'], counts['documented_names'],
             counts['undocumented_names'], counts['dead_names']))
    if fails:
        print('test_flags_registry: %d failures' % fails)
        return 1
    print('test_flags_registry: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
