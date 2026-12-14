# MANO model files

Place licensed MANO model files here:

```text
models/mano/MANO_RIGHT.pkl
models/mano/MANO_LEFT.pkl
```

Download source:

```text
https://mano.is.tue.mpg.de/
```

The MANO files require account login and license acceptance. Do not commit the
`.pkl` files; they are ignored by `.gitignore`.

The integrated offline editor uses the right-hand model, fixed shape coefficients,
bounded joint rotations and a closed wrist cap. Launch from the project root:

```powershell
conda activate srt
python -m pip install -r requirements.txt -r requirements-tracking.txt
python control/digital_twin_gui.py --demo
```

The same MANO vertices and capped faces are rendered and passed to the built-in
BEM. Dragging uses inverse kinematics with fixed bone lengths, rather than moving
individual skin vertices. The model files remain local and ignored by Git.
See [the digital twin guide](../../docs/HAND_DIGITAL_TWIN.md) for the angle limits
and verification command. The older static BEM example uses
`data/meshes/hand_watertight.vtk`, not this articulated model:

```powershell
python src/main.py --config src/examples/bem_hand_16x16.yaml
```
