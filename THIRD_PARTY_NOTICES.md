# Third-party notices

## Parallel Bundle Adjustment

`third_party/pba/` contains the Parallel Bundle Adjustment source snapshot
vendored from the local `pba-new` project. The original copyright notices,
license text, history and documentation are retained in that directory.

This code is distributed under the GNU General Public License, version 3,
as provided by [`third_party/pba/COPYING`](third_party/pba/COPYING). Changes
made to that code remain subject to the applicable GPLv3 requirements.

## Spirula Studio

The CUDA bundle-adjustment implementation in `src/` uses an independently
implemented coarse Sim3/low-frequency correction based on algorithmic ideas
studied from Spirula Studio. No Spirula Studio source file is included in
this repository. Spirula Studio is a separate GPLv3 project:

<https://github.com/harry7557558/spirula-studio>

If future changes copy or adapt source code from Spirula Studio, those files
must be moved out of the MIT-licensed `src/` area or their licensing must be
reviewed before distribution.
