# Security policy

## Supported versions

We fix security problems in the latest release only. plainmetrics is
young, so please upgrade to the newest version before reporting.

## Reporting a problem

Please do not open a public issue for a security problem.

Use GitHub's private vulnerability reporting instead:
https://github.com/arhammeister/plainmetrics/security/advisories/new
(or open the **Security** tab and choose **Report a vulnerability**). Only
the maintainers can see the report.

Tell us what you found, how to reproduce it, and which version you used.

## What to expect

- We reply within 14 days to say we received the report.
- We aim to fix confirmed problems of medium severity or higher within 60
  days, and sooner when we can.
- We agree a disclosure date with you, normally within 90 days of the
  report, and publish an advisory once a fix is released.
- We credit reporters in the release notes, unless you ask us not to.

## Scope

plainmetrics runs statistical tests on data you give it. It does not
open network connections, read files on its own, or run code from its
input. The main risks are in its dependencies (numpy, pandas, scipy,
statsmodels), which Dependabot watches for us.
