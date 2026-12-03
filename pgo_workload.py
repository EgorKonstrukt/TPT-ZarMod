#!/usr/bin/env python3
"""ZarMod PGO workload save generator.

Builds a valid Powder Toy .cps (OPSS format) exercising the hot paths:
falling powder (DUST), liquids (WATR), fire (FIRE), live electric grid
(METL/SPRK/BTRY/PSCN/NSCN/INST) and photons (ELEC).

Format mirrors GameSave::serialiseOPS (src/client/GameSave.cpp):
  file = header(12) + bz2(BSON doc)
  header = 'OPSS1' + SAVE_VERSION + CELL + blockW + blockH + bsonLenLE32
  BSON doc fields: parts (bin USER), partsPos (bin USER), pmapbits (int),
                   paused/gravityMode/airMode/edgeMode.

Usage: python pgo_workload.py [out.cps]
"""
import bz2
import struct
import sys

W, H = 612, 384
CELL = 4
SAVE_VERSION = 97

# Element IDs (build/src/ElementNumbers.h)
DUST, WATR, FIRE = 1, 2, 4
METL, SPRK = 14, 15
PSCN, NSCN = 35, 36
BTRY = 53
INST = 106
ELEC = 136


def enc(type_id, temp_off=1, life=None, tmp=None, ctype=None,
        vx=None, vy=None, tmp2=None):
    """Encode one particle. Returns bytes (without pos)."""
    fd = 0
    body = bytearray()
    body.append(temp_off & 0xFF)
    if life is not None:
        assert 0 <= life <= 0xFFFF
        fd |= 1 << 1
        body.append(life & 0xFF)
        if life & 0xFF00:
            fd |= 1 << 2
            body.append((life >> 8) & 0xFF)
    if tmp is not None:
        assert 0 <= tmp <= 0xFFFF
        fd |= 1 << 3
        body.append(tmp & 0xFF)
        if tmp & 0xFF00:
            fd |= 1 << 4
            body.append((tmp >> 8) & 0xFF)
    if ctype is not None:
        fd |= 1 << 5
        body.append(ctype & 0xFF)
        assert ctype <= 0xFF
    if vx is not None:
        fd |= 1 << 7
        v = int(vx * 16.0 + 127.5)
        body.append(max(0, min(255, v)))
    if vy is not None:
        fd |= 1 << 8
        v = int(vy * 16.0 + 127.5)
        body.append(max(0, min(255, v)))
    if tmp2 is not None:
        fd |= 1 << 10
        body.append(tmp2 & 0xFF)
        if tmp2 & 0xFF00:
            fd |= 1 << 11
            body.append((tmp2 >> 8) & 0xFF)
    return bytes([type_id & 0xFF]) + struct.pack('<H', fd) + bytes(body)


def cstr(s):
    return s.encode() + b'\x00'


def b_el(t, k, v):
    return bytes([t]) + cstr(k) + v


def b_int(k, v):
    return b_el(0x10, k, struct.pack('<i', v))


def b_bool(k, v):
    return b_el(0x08, k, bytes([1 if v else 0]))


def b_bin(k, data):
    return b_el(0x05, k, struct.pack('<i', len(data)) + b'\x80' + data)


def b_doc(d):
    return struct.pack('<i', len(d) + 5) + d + b'\x00'


def build():
    cells = {}
    occ = set()

    def put(x, y, blob):
        assert 0 <= x < W and 0 <= y < H, (x, y)
        assert (x, y) not in occ, (x, y)
        occ.add((x, y))
        cells.setdefault((x, y), []).append(blob)

    # 1. DUST pile: x 150..461, y 300..383
    for y in range(300, 384):
        for x in range(150, 462):
            put(x, y, enc(DUST, temp_off=1))

    # 2. METL wire: horizontal y=200 x=100..511, vertical x=300 y=110..199
    for x in range(100, 512):
        put(x, 200, enc(METL, temp_off=1))
    for y in range(110, 200):
        put(300, y, enc(METL, temp_off=1))

    # 3. SPRK seeds on the wire (live sparks, ctype=METL)
    for x in range(100, 512, 5):
        # replace METL with SPRK: remove then put
        occ.discard((x, 200))
        cells[(x, 200)] = [enc(SPRK, temp_off=1, life=4, ctype=METL)]

    # 4. BTRY cells above the wire (continuous spark source)
    for x in (120, 200, 280, 360, 440, 500):
        put(x, 199, enc(BTRY, temp_off=1))

    # 5. PSCN / NSCN rows
    for x in range(100, 251):
        put(x, 220, enc(PSCN, temp_off=1))
        put(x, 224, enc(NSCN, temp_off=1))
        if x % 7 == 0:
            occ.discard((x, 220))
            cells[(x, 220)] = [enc(SPRK, temp_off=1, life=4, ctype=PSCN)]

    # 6. INST block with one SPRK seed (covers FloodINST path)
    for y in range(100, 121):
        for x in range(480, 501):
            put(x, y, enc(INST, temp_off=1))
    occ.discard((490, 110))
    cells[(490, 110)] = [enc(SPRK, temp_off=1, life=4, ctype=INST)]

    # 7. WATR pool
    for y in range(250, 271):
        for x in range(100, 181):
            put(x, y, enc(WATR, temp_off=1))

    # 8. FIRE dots (life-dec + kill path coverage)
    for y in range(280, 299, 2):
        for x in range(150, 462, 6):
            if (x, y) not in occ:
                put(x, y, enc(FIRE, temp_off=1, life=40))

    # 9. ELEC dots in empty area (photon map + ELEC update coverage)
    for i, (x, y) in enumerate([(x, yy) for yy in range(40, 90, 4)
                                for x in range(380, 560, 4)]):
        put(x, y, enc(ELEC, temp_off=201 + (i % 3),
                       life=680 - (i % 100)))

    # Serialize: partsPos (3 bytes BE per cell) + partsData row-major.
    pos = bytearray()
    data = bytearray()
    n = 0
    for yy in range(H):
        for xx in range(W):
            lst = cells.get((xx, yy), [])
            c = len(lst)
            assert c <= 1
            pos += bytes([(c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF])
            for blob in lst:
                data += blob
                n += 1
    print('particles: %d, partsData: %d bytes, partsPos: %d bytes'
          % (n, len(data), len(pos)))

    doc = (b_bin('parts', bytes(data)) +
           b_bin('partsPos', bytes(pos)) +
           b_int('pmapbits', 8) +
           b_bool('paused', False) +
           b_int('gravityMode', 0) +
           b_int('airMode', 0) +
           b_int('edgeMode', 0))
    bson = b_doc(doc)
    comp = bz2.compress(bson, 9)
    header = (b'OPS1' + bytes([SAVE_VERSION, CELL, W // CELL, H // CELL]) +
              struct.pack('<I', len(bson)))
    return header + comp


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'pgo_workload.cps'
    blob = build()
    with open(out, 'wb') as f:
        f.write(blob)
    print('wrote %s (%d bytes)' % (out, len(blob)))


if __name__ == '__main__':
    main()
