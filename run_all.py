"""
Runs the inspector on every provided test image + the synthetic Problem 2 tests,
writes the reports to ./outputs and checks each result against the expected answer.

    python run_all.py --data ..\\data\\AI_sample_CAD

Exit code 0 = all cases pass.
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cad_inspector as ci  # noqa: E402

# Expected non-PRESENT verdicts (stencil value -> status). Every other visible part must be PRESENT.
# Ground truth: pixel difference between each test image and the complete photo BG_00.png,
# checked visually; synthetic cases are known by construction (make_synthetic_tests.py).
CASES = [
    # (report name, real image, data sub-folder, expected)
    ('case1_reference_complete', 'BG_00.png', '', {}),
    ('case1_TestImage', 'BG_00_TestImage.png', '', {10: 'ABSENT', 24: 'ABSENT'}),
    ('case1_TestImage2', 'BG_00_TestImage2.png', '', {}),
    ('case1_TestImage3', 'BG_00_TestImage3.png', '', {25: 'ABSENT'}),
    ('case2_BG_00', 'TestCase2/BG_00.png', 'TestCase2', {30: 'ABSENT', 31: 'ABSENT'}),
    ('synthetic_shifted', '@synth_shifted.png', '', {7: 'MISPLACED', 25: 'MISPLACED'}),
    ('synthetic_scaled', '@synth_scaled.png', '', {9: 'WRONG_SIZE', 23: 'WRONG_SIZE'}),
    ('synthetic_missing', '@synth_missing.png', '', {8: 'ABSENT', 22: 'ABSENT'}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data', 'AI_sample_CAD'))
    ap.add_argument('--out', default=os.path.join(HERE, 'outputs'))
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    synth_dir = os.path.join(a.out, 'synthetic_inputs')

    subprocess.run([sys.executable, os.path.join(HERE, 'make_synthetic_tests.py'),
                    '--real', os.path.join(data, 'BG_00.png'),
                    '--mask', os.path.join(data, 'Mask_00_00.bmp'), '--out', synth_dir], check=True)

    failures = []
    for name, real, sub, expected in CASES:
        real_p = os.path.join(synth_dir, real[1:]) if real.startswith('@') else os.path.join(data, real)
        d = os.path.join(data, sub)
        res = ci.inspect(real_p, os.path.join(d, 'FG_00.png'), os.path.join(d, 'Mask_00_00.bmp'),
                         os.path.join(d, '0000.json'), a.out, name)
        got = {v: r['status'] for v, r in res.items() if r['status'] not in ('PRESENT', 'NOT_VISIBLE')}
        if got != expected:
            failures.append((name, expected, got))

    print('\n' + '=' * 60)
    for name, _, _, expected in CASES:
        bad = next((f for f in failures if f[0] == name), None)
        print(f"{'FAIL' if bad else 'PASS'}  {name:28s} expected {expected or 'all present'}"
              + (f'  got {bad[2] or "all present"}' if bad else ''))
    print('=' * 60)
    print(f'{len(CASES) - len(failures)}/{len(CASES)} cases pass. Reports in: {os.path.abspath(a.out)}')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
