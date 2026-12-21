"""Despill / respill models for CorridorKey 2.0.

One pass of a model gives the matte, the despilled foreground (A) and two parts, N (the screen's light removed) and
G (the screen's light turned neutral grey). Any respill colour m is then FG(m) = N + m * (G - N) in scene-linear
light. Two architectures: CorridorKey 2 (CK2, upstream's network plus N / G heads) and GreenFormer (CorridorKey 1).
"""
