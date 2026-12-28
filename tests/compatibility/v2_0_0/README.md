# VAMOS 2.0 compatibility baseline

These files are the machine-readable baseline for the stable VAMOS 2.0 Python
API, CLI, exit codes, algorithm configuration, and artifact schemas.

`stable_public_api.json` records the signature (parameter names, kinds, and
defaults; not annotations) of every stable callable and of the public methods of
the stable classes. `stable_algorithm_configs.json` records the built-in
algorithm identifiers, and the fields, the field defaults and the output of
`Config.default()` of the stable configuration classes. The generator reads the
stable CLI arguments from the argparse parsers rather than from the help text,
and the exit codes from the code that maps outcomes to codes.

The check accepts what a 2.x release may add:

- a built-in algorithm identifier, but not the loss of one;
- an optional configuration field after the frozen ones, with a default;
- a keyword-only argument with a default. Every frozen parameter must keep its
  name, kind, default and order, and a new positional argument or a new argument
  without a default fails.

After a reviewed change of a frozen value, the generator rewrites only the values
that changed; what was added after 2.0 stays out of the snapshots.

Regenerate the snapshots only through:

```bash
python tools/generate_compatibility_snapshots.py
```

Until VAMOS 2.0.0 is released, a change that 2.0 makes to the stable surface
regenerates them. From then on, changing a snapshot requires explicit
compatibility review.
