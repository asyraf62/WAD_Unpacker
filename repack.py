import argparse
import json
import os
import struct
import zlib
from PIL import Image

try:
    import lz4.block
    import lz4.frame
    HAS_LZ4 = True
except ImportError:
    HAS_LZ4 = False

GXT_TYPE_SWIZZLED = 0x60000000
GXT_TYPE_CUBE = 0x40000000

FMT_U8_R = 0x00000000
FMT_U5U6U5_RGB = 0x05000000
FMT_U1U5U5U5_ARGB = 0x06000000
FMT_U4U4U4U4_ARGB = 0x07000000
FMT_U8U8U8U8_ARGB = 0x0C000000
FMT_U8U8U8_RGB = 0x0D000000
FMT_UBC1_ABGR = 0x85000000
FMT_UBC2_ABGR = 0x86000000
FMT_UBC3_ABGR = 0x87000000


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def morton_2d(x: int, y: int) -> int:
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555

    y = (y | (y << 8)) & 0x00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F
    y = (y | (y << 2)) & 0x33333333
    y = (y | (y << 1)) & 0x55555555
    return x | (y << 1)


def swizzle_vita(linear_data: bytes, width: int, height: int, bpp_bytes: int) -> bytes:
    w_pad = next_pow2(width)
    h_pad = next_pow2(height)
    min_dim = min(w_pad, h_pad)
    out = bytearray((w_pad * h_pad) * bpp_bytes)

    for y in range(height):
        for x in range(width):
            if w_pad >= h_pad:
                tile_idx = x // min_dim
                local_x = x % min_dim
                local_y = y
            else:
                tile_idx = y // min_dim
                local_x = x
                local_y = y % min_dim

            dst_idx = tile_idx * (min_dim * min_dim) + morton_2d(local_x, local_y)
            src_off = (y * width + x) * bpp_bytes
            dst_off = dst_idx * bpp_bytes

            if dst_off + bpp_bytes <= len(out) and src_off + bpp_bytes <= len(linear_data):
                out[dst_off : dst_off + bpp_bytes] = linear_data[src_off : src_off + bpp_bytes]

    return bytes(out)


def _pack_rgb565(r: int, g: int, b: int) -> int:
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def encode_bcn_blocks(img: Image.Image, fmt: int) -> bytes:
    """Encoder blok DXT1/DXT3/DXT5 dengan urutan piksel Morton Z-order intra-blok 4x4."""
    rgba_img = img.convert("RGBA")
    w, h = rgba_img.size
    block_w = max(1, (w + 3) // 4)
    block_h = max(1, (h + 3) // 4)

    padded = Image.new("RGBA", (block_w * 4, block_h * 4), (0, 0, 0, 0))
    padded.paste(rgba_img, (0, 0))
    pixels = padded.load()

    out = bytearray()
    for by in range(block_h):
        for bx in range(block_w):
            # Susun 16 piksel blok sesuai urutan Morton Z-order (indeks 0..15)
            block_px = [None] * 16
            for py in range(4):
                for px in range(4):
                block_px = [pixels[bx * 4 + px, by * 4 + py] for py in range(4) for px in range(4)]


            if fmt == FMT_UBC2_ABGR:
                alpha_bits = 0
                for i, (_, _, _, a) in enumerate(block_px):
                    alpha_bits |= (a >> 4) << (i * 4)
                out += struct.pack("<Q", alpha_bits)
            elif fmt == FMT_UBC3_ABGR:
                alphas = [p[3] for p in block_px]
                a0, a1 = max(alphas), min(alphas)
                if a0 == a1:
                    lut = [a0] * 8
                else:
                    lut = [
                        a0, a1,
                        (6 * a0 + 1 * a1) // 7, (5 * a0 + 2 * a1) // 7,
                        (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                        (2 * a0 + 5 * a1) // 7, (1 * a0 + 6 * a1) // 7,
                    ]
                a_bits = 0
                for i, a in enumerate(alphas):
                    best_idx = min(range(8), key=lambda idx: abs(lut[idx] - a))
                    a_bits |= best_idx << (i * 3)
                out += bytes([a0, a1]) + a_bits.to_bytes(6, "little")

            has_transparent = fmt == FMT_UBC1_ABGR and any(p[3] < 128 for p in block_px)
            opaque_px = [p for p in block_px if not (fmt == FMT_UBC1_ABGR and p[3] < 128)]

            if not opaque_px:
                c0, c1 = 0, 0
                palette = [(0, 0, 0)] * 4
            else:
                min_p = min(opaque_px, key=lambda p: p[0] * 30 + p[1] * 59 + p[2] * 11)
                max_p = max(opaque_px, key=lambda p: p[0] * 30 + p[1] * 59 + p[2] * 11)
                c0 = _pack_rgb565(max_p[0], max_p[1], max_p[2])
                c1 = _pack_rgb565(min_p[0], min_p[1], min_p[2])

                if has_transparent:
                    if c0 > c1:
                        c0, c1 = c1, c0
                else:
                    if c0 < c1:
                        c0, c1 = c1, c0
                    elif c0 == c1 and c0 > 0:
                        c1 -= 1

                r0, g0, b0 = ((c0 >> 11) & 0x1F) * 255 // 31, ((c0 >> 5) & 0x3F) * 255 // 63, (c0 & 0x1F) * 255 // 31
                r1, g1, b1 = ((c1 >> 11) & 0x1F) * 255 // 31, ((c1 >> 5) & 0x3F) * 255 // 63, (c1 & 0x1F) * 255 // 31

                if c0 > c1 or fmt != FMT_UBC1_ABGR:
                    palette = [
                        (r0, g0, b0),
                        (r1, g1, b1),
                        ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3),
                        ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3),
                    ]
                else:
                    palette = [
                        (r0, g0, b0),
                        (r1, g1, b1),
                        ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2),
                        None,
                    ]

            code_bits = 0
            valid_indices = [k for k, col in enumerate(palette) if col is not None]
            for i, (r, g, b, a) in enumerate(block_px):
                if fmt == FMT_UBC1_ABGR and a < 128 and palette[3] is None:
                    idx = 3
                else:
                    idx = min(
                        valid_indices,
                        key=lambda k: (palette[k][0] - r) ** 2 + (palette[k][1] - g) ** 2 + (palette[k][2] - b) ** 2,
                    )
                code_bits |= idx << (i * 2)

            out += struct.pack("<HHI", c0, c1, code_bits)

    return bytes(out)



def encode_texture(img: Image.Image, width: int, height: int, tex_type: int, tex_format: int) -> bytes:
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    base_fmt = tex_format & 0xFF000000
    swizzle_mode = tex_type & 0xF0000000
    if swizzle_mode in (0x60000000, 0x40000000, 0x20000000):
        is_swizzled = True
    elif base_fmt in (FMT_UBC1_ABGR, FMT_UBC2_ABGR, FMT_UBC3_ABGR, FMT_U8U8U8U8_ARGB):
        # Paksa unswizzle jika tex_type bukan linear murni (misal 0x00000001 / 0x00000002 / dll.)
        # Ubah menjadi `is_swizzled = True` jika SEMUA tekstur di WAD Anda terbukti swizzled
        is_swizzled = True
    else:
        is_swizzled = False

    if base_fmt in (FMT_UBC1_ABGR, FMT_UBC2_ABGR, FMT_UBC3_ABGR):
        block_w = max(1, (width + 3) // 4)
        block_h = max(1, (height + 3) // 4)
        block_bytes = 8 if base_fmt == FMT_UBC1_ABGR else 16
        linear_blocks = encode_bcn_blocks(img, base_fmt)
        return swizzle_vita(linear_blocks, block_w, block_h, block_bytes) if is_swizzled else linear_blocks

    if base_fmt == FMT_U8U8U8U8_ARGB:
        linear = img.convert("RGBA").tobytes("raw", "BGRA")
        return swizzle_vita(linear, width, height, 4) if is_swizzled else linear

    if base_fmt == FMT_U8U8U8_RGB:
        linear = img.convert("RGB").tobytes("raw", "BGR")
        return swizzle_vita(linear, width, height, 3) if is_swizzled else linear

    if base_fmt in (FMT_U5U6U5_RGB, FMT_U1U5U5U5_ARGB, FMT_U4U4U4U4_ARGB):
        rgba = img.convert("RGBA").tobytes()
        linear = bytearray(width * height * 2)
        for i in range(width * height):
            r, g, b, a = rgba[i * 4 : i * 4 + 4]
            if base_fmt == FMT_U5U6U5_RGB:
                val = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
            elif base_fmt == FMT_U1U5U5U5_ARGB:
                val = ((1 if a >= 128 else 0) << 15) | ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
            else:
                val = ((a >> 4) << 12) | ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4)
            struct.pack_into("<H", linear, i * 2, val)
        return swizzle_vita(bytes(linear), width, height, 2) if is_swizzled else bytes(linear)

    if base_fmt == FMT_U8_R:
        linear = img.convert("L").tobytes()
        return swizzle_vita(linear, width, height, 1) if is_swizzled else linear

    raise ValueError(f"Format GXT belum didukung untuk repack: 0x{tex_format:08X}")


def compress_chunk(data: bytes, comp_type: str) -> bytes:
    if comp_type == "zlib":
        return zlib.compress(data, level=9)
    if comp_type == "lz4_frame" and HAS_LZ4:
        return lz4.frame.compress(data)
    if comp_type == "lz4_block" and HAS_LZ4:
        return struct.pack("<I", len(data)) + lz4.block.compress(data, store_size=False)
    return data


def rebuild_gxt_from_manifest_entry(work_dir: str, entry: dict) -> bytes | None:
    """Membaca GXT asli dan menyuntikkan semua PNG sub-tekstur milik entri ini."""
    gxt_path = os.path.join(work_dir, entry["gxt_file"])
    if not os.path.isfile(gxt_path):
        return None

    with open(gxt_path, "rb") as gf:
        gxt_buf = bytearray(gf.read())

    modified = False
    for tex in entry.get("textures", []):
        png_path = os.path.join(work_dir, tex["png_file"])
        if not os.path.isfile(png_path):
            continue

        img = Image.open(png_path)
        encoded = encode_texture(
            img,
            tex["width"],
            tex["height"],
            tex["tex_type"],
            tex["tex_format"],
        )
        d_off = tex["data_offset"]
        t_size = tex["tex_size"]
        write_len = min(len(encoded), t_size)
        gxt_buf[d_off : d_off + write_len] = encoded[:write_len]
        modified = True

    return bytes(gxt_buf) if modified else None


def batch_repack_from_folder(work_dir: str, out_wad_path: str | None = None, orig_wad_override: str | None = None):
    manifest_path = os.path.join(work_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"Error: 'manifest.json' tidak ditemukan di dalam '{work_dir}'")
        return

    with open(manifest_path, "r", encoding="utf-8") as mf:
        manifest = json.load(mf)

    orig_wad_path = orig_wad_override or manifest["source_wad"]
    if not os.path.isfile(orig_wad_path):
        print(f"Error: File WAD asli tidak ditemukan -> {orig_wad_path}")
        print("Gunakan opsi --orig-wad <path_ke_wad_asli> jika file WAD dipindahkan.")
        return

    if not out_wad_path:
        base, ext = os.path.splitext(manifest["source_filename"])
        out_wad_path = f"{base}_repacked{ext}"

    with open(orig_wad_path, "rb") as wf:
        orig_wad = wf.read()

    container_type = manifest.get("container_type", "RAW")
    print(f"Memulai Batch Repack [{container_type}] dari '{work_dir}/'...")

    # --- MODE 1: AGAR (Bangun ulang seluruh tabel direktori & data blob) ---
    if container_type == "AGAR":
        magic, ver_maj, ver_min, header_size, file_count = struct.unpack_from("<4sIIII", orig_wad, 0)
        cursor = 20
        all_entries = []
        for idx in range(file_count):
            name_len = struct.unpack_from("<I", orig_wad, cursor)[0]
            cursor += 4
            raw_name = orig_wad[cursor : cursor + name_len]
            cursor += name_len
            file_size, file_offset = struct.unpack_from("<QQ", orig_wad, cursor)
            cursor += 16
            all_entries.append({
                "index": idx,
                "raw_name": raw_name,
                "orig_size": file_size,
                "orig_offset": file_offset,
            })

        data_base = max(cursor, header_size)
        manifest_map = {e["entry_index"]: e for e in manifest["entries"]}

        new_data_blob = bytearray()
        repacked_count = 0

        for item in all_entries:
            idx = item["index"]
            abs_off = data_base + item["orig_offset"]
            orig_chunk = orig_wad[abs_off : abs_off + item["orig_size"]]

            if idx in manifest_map:
                m_entry = manifest_map[idx]
                rebuilt_gxt = rebuild_gxt_from_manifest_entry(work_dir, m_entry)
                if rebuilt_gxt is not None:
                    chunk_to_write = compress_chunk(rebuilt_gxt, m_entry["compression"])
                    repacked_count += 1
                    print(f"  [OK] Entry #{idx}: {m_entry['internal_name']} ({len(chunk_to_write)}B)")
                else:
                    chunk_to_write = orig_chunk
            else:
                chunk_to_write = orig_chunk

            item["new_offset"] = len(new_data_blob)
            item["new_size"] = len(chunk_to_write)
            new_data_blob += chunk_to_write

            pad = (16 - (len(new_data_blob) % 16)) % 16
            new_data_blob += b"\x00" * pad

        out_buf = bytearray()
        out_buf += struct.pack("<4sIIII", magic, ver_maj, ver_min, header_size, file_count)
        for item in all_entries:
            out_buf += struct.pack("<I", len(item["raw_name"]))
            out_buf += item["raw_name"]
            out_buf += struct.pack("<QQ", item["new_size"], item["new_offset"])

        if len(out_buf) < data_base:
            out_buf += b"\x00" * (data_base - len(out_buf))
        out_buf += new_data_blob

        with open(out_wad_path, "wb") as out_f:
            out_f.write(out_buf)

        print(f"\nSelesai: {repacked_count} GXT ter-repack otomatis -> '{out_wad_path}'")

    # --- MODE 2: RAW / ZLIB In-Place Patcher ---
    else:
        out_buf = bytearray(orig_wad)
        repacked_count = 0

        # Kelompokkan entri zlib berdasarkan offset blok terkompresinya
        zlib_groups: dict[int, list[dict]] = {}
        raw_entries: list[dict] = []

        for entry in manifest["entries"]:
            if entry["compression"] == "zlib":
                zlib_groups.setdefault(entry["orig_abs_offset"], []).append(entry)
            else:
                raw_entries.append(entry)

        # 2A. Patch GXT mentah
        for entry in raw_entries:
            rebuilt_gxt = rebuild_gxt_from_manifest_entry(work_dir, entry)
            if rebuilt_gxt is not None:
                off = entry["orig_abs_offset"]
                slot_size = entry["orig_packed_size"]
                if len(rebuilt_gxt) <= slot_size:
                    out_buf[off : off + len(rebuilt_gxt)] = rebuilt_gxt
                    repacked_count += 1
                    print(f"  [OK] RAW GXT @ 0x{off:X} ({entry['gxt_file']})")
                else:
                    print(f"  [SKIP] {entry['gxt_file']} melebihi slot asli ({len(rebuilt_gxt)} > {slot_size})")

        # 2B. Patch blok zlib (dekompresi blok asli -> timpa semua GXT di dalamnya -> kompresi ulang)
        for z_off, group in zlib_groups.items():
            orig_comp_size = group[0]["orig_packed_size"]
            decompressed_block = bytearray(zlib.decompress(orig_wad[z_off : z_off + orig_comp_size]))
            block_changed = False

            for entry in group:
                rebuilt_gxt = rebuild_gxt_from_manifest_entry(work_dir, entry)
                if rebuilt_gxt is not None:
                    inner_off = entry["inner_gxt_offset"]
                    inner_size = entry["inner_gxt_size"]
                    if len(rebuilt_gxt) <= inner_size:
                        decompressed_block[inner_off : inner_off + len(rebuilt_gxt)] = rebuilt_gxt
                        block_changed = True
                        repacked_count += 1
                        print(f"  [OK] ZLIB GXT @ 0x{z_off:X}+0x{inner_off:X} ({entry['gxt_file']})")

            if block_changed:
                recompressed = zlib.compress(bytes(decompressed_block), level=9)
                if len(recompressed) <= orig_comp_size:
                    # Isi sisa byte dengan 0x00 agar ukuran total arsip tidak bergeser
                    padded_comp = recompressed + (b"\x00" * (orig_comp_size - len(recompressed)))
                    out_buf[z_off : z_off + orig_comp_size] = padded_comp
                else:
                    print(
                        f"  [WARN] Blok zlib @ 0x{z_off:X} lebih besar setelah dikompresi ulang "
                        f"({len(recompressed)}B > {orig_comp_size}B). Pertimbangkan kurangi kompleksitas warna gambar."
                    )

        with open(out_wad_path, "wb") as out_f:
            out_f.write(out_buf)

        print(f"\nSelesai: {repacked_count} tekstur ter-repack otomatis -> '{out_wad_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch repack seluruh folder PNG kembali ke .wad_psp2 via manifest.json.")
    parser.add_argument("work_dir", help="Folder hasil ekstrak yang berisi manifest.json dan subfolder png/")
    parser.add_argument("-o", "--output", help="Nama file .wad_psp2 output (default: <nama_asli>_repacked.wad_psp2)")
    parser.add_argument("--orig-wad", help="Path manual ke .wad_psp2 asli jika lokasinya berubah sejak unpack")
    args = parser.parse_args()
    batch_repack_from_folder(args.work_dir, args.output, args.orig_wad)
