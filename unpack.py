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

# --- Konstanta Vita GXT ---
GXT_TYPE_SWIZZLED = 0x60000000
GXT_TYPE_CUBE = 0x40000000

FMT_U8_R = 0x00000000
FMT_U5U6U5_RGB = 0x05000000
FMT_U1U5U5U5_ARGB = 0x06000000
FMT_U4U4U4U4_ARGB = 0x07000000
FMT_U8U8U8U8_ARGB = 0x0C000000
FMT_U8U8U8_RGB = 0x0D000000
FMT_UBC1_ABGR = 0x85000000  # DXT1
FMT_UBC2_ABGR = 0x86000000  # DXT3
FMT_UBC3_ABGR = 0x87000000  # DXT5
FMT_P8_ABGR = 0x95000000    # 8-bit paletted

def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

def morton_2d(x: int, y: int) -> int:
    """Interleaves bits mengikuti konvensi PowerVR SGX PS Vita (Y di bit genap, X di bit ganjil)."""
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555

    y = (y | (y << 8)) & 0x00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F
    y = (y | (y << 2)) & 0x33333333
    y = (y | (y << 1)) & 0x55555555

    return y | (x << 1)

def unswizzle_vita(data: bytes, width: int, height: int, bpp_bytes: int) -> bytes:
    w_pad = next_pow2(width)
    h_pad = next_pow2(height)
    min_dim = min(w_pad, h_pad)
    out = bytearray(width * height * bpp_bytes)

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

            src_idx = tile_idx * (min_dim * min_dim) + morton_2d(local_x, local_y)
            src_off = src_idx * bpp_bytes
            dst_off = (y * width + x) * bpp_bytes

            if src_off + bpp_bytes <= len(data):
                out[dst_off : dst_off + bpp_bytes] = data[src_off : src_off + bpp_bytes]

    return bytes(out)

def _decode_rgb565(c: int) -> tuple[int, int, int]:
    r = ((c >> 11) & 0x1F) * 255 // 31
    g = ((c >> 5) & 0x3F) * 255 // 63
    b = (c & 0x1F) * 255 // 31
    return r, g, b

def decode_bcn_blocks(linear_blocks: bytes, block_w: int, block_h: int, fmt: int) -> Image.Image:
    """Dekoder blok DXT1/DXT3/DXT5 dengan pemetaan Morton Z-order intra-blok 4x4."""
    width = block_w * 4
    height = block_h * 4
    rgba = bytearray(width * height * 4)
    block_size = 8 if fmt == FMT_UBC1_ABGR else 16

    for by in range(block_h):
        for bx in range(block_w):
            b_idx = (by * block_w + bx) * block_size
            if b_idx + block_size > len(linear_blocks):
                continue

            # 1. Hitung 16 nilai alpha per blok
            alphas = [255] * 16
            if fmt == FMT_UBC2_ABGR:
                alpha_bits = struct.unpack_from("<Q", linear_blocks, b_idx)[0]
                for i in range(16):
                    alphas[i] = ((alpha_bits >> (i * 4)) & 0xF) * 17
                color_off = b_idx + 8
            elif fmt == FMT_UBC3_ABGR:
                a0, a1 = linear_blocks[b_idx], linear_blocks[b_idx + 1]
                lut = [a0, a1]
                if a0 > a1:
                    lut += [
                        (6 * a0 + 1 * a1) // 7, (5 * a0 + 2 * a1) // 7,
                        (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                        (2 * a0 + 5 * a1) // 7, (1 * a0 + 6 * a1) // 7,
                    ]
                else:
                    lut += [
                        (4 * a0 + 1 * a1) // 5, (3 * a0 + 2 * a1) // 5,
                        (2 * a0 + 3 * a1) // 5, (1 * a0 + 4 * a1) // 5,
                        0, 255,
                    ]
                a_bits = int.from_bytes(linear_blocks[b_idx + 2 : b_idx + 8], "little")
                for i in range(16):
                    alphas[i] = lut[(a_bits >> (i * 3)) & 0x7]
                color_off = b_idx + 8
            else:
                color_off = b_idx

            # 2. Hitung 4 warna palet RGB565 per blok
            c0, c1, code_bits = struct.unpack_from("<HHI", linear_blocks, color_off)
            r0, g0, b0 = _decode_rgb565(c0)
            r1, g1, b1 = _decode_rgb565(c1)

            if c0 > c1 or fmt != FMT_UBC1_ABGR:
                colors = [
                    (r0, g0, b0, 255),
                    (r1, g1, b1, 255),
                    ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255),
                    ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255),
                ]
            else:
                colors = [
                    (r0, g0, b0, 255),
                    (r1, g1, b1, 255),
                    ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
                    (0, 0, 0, 0),
                ]

            for py in range(4):
                for px in range(4):
                   p_idx = py * 4 + px
                   c_idx = (code_bits >> (p_idx * 2)) & 0x3
                   r, g, b, a = colors[c_idx]
                   if fmt != FMT_UBC1_ABGR:
                       a = alphas[p_idx]
                   dst = ((by * 4 + py) * width + (bx * 4 + px)) * 4
                   rgba[dst : dst + 4] = bytes((r, g, b, a))

    return Image.frombytes("RGBA", (width, height), bytes(rgba))



def decode_texture(
    tex_data: bytes, width: int, height: int, tex_type: int, tex_format: int, palettes: bytes
) -> Image.Image:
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
        linear_blocks = (
            unswizzle_vita(tex_data, block_w, block_h, block_bytes) if is_swizzled else tex_data
        )
        img = decode_bcn_blocks(linear_blocks, block_w, block_h, base_fmt)
        return img.crop((0, 0, width, height))

    if base_fmt == FMT_U8U8U8U8_ARGB:
        raw = unswizzle_vita(tex_data, width, height, 4) if is_swizzled else tex_data
        return Image.frombytes("RGBA", (width, height), raw, "raw", "BGRA")

    if base_fmt == FMT_U8U8U8_RGB:
        raw = unswizzle_vita(tex_data, width, height, 3) if is_swizzled else tex_data
        return Image.frombytes("RGB", (width, height), raw, "raw", "BGR")

    if base_fmt in (FMT_U5U6U5_RGB, FMT_U1U5U5U5_ARGB, FMT_U4U4U4U4_ARGB):
        raw = unswizzle_vita(tex_data, width, height, 2) if is_swizzled else tex_data
        rgba = bytearray(width * height * 4)
        for i in range(width * height):
            val = struct.unpack_from("<H", raw, i * 2)[0]
            if base_fmt == FMT_U5U6U5_RGB:
                r = ((val >> 11) & 0x1F) * 255 // 31
                g = ((val >> 5) & 0x3F) * 255 // 63
                b = (val & 0x1F) * 255 // 31
                a = 255
            elif base_fmt == FMT_U1U5U5U5_ARGB:
                a = 255 if (val >> 15) & 1 else 0
                r = ((val >> 10) & 0x1F) * 255 // 31
                g = ((val >> 5) & 0x1F) * 255 // 31
                b = (val & 0x1F) * 255 // 31
            else:
                a = ((val >> 12) & 0xF) * 17
                r = ((val >> 8) & 0xF) * 17
                g = ((val >> 4) & 0xF) * 17
                b = (val & 0xF) * 17
            rgba[i * 4 : i * 4 + 4] = bytes((r, g, b, a))
        return Image.frombytes("RGBA", (width, height), bytes(rgba))

    if base_fmt in (FMT_P8_ABGR, FMT_U8_R):
        raw = unswizzle_vita(tex_data, width, height, 1) if is_swizzled else tex_data
        if base_fmt == FMT_U8_R:
            return Image.frombytes("L", (width, height), raw)
        pal = [
            (palettes[i + 2], palettes[i + 1], palettes[i], palettes[i + 3])
            for i in range(0, min(len(palettes), 1024), 4)
        ]
        rgba = bytearray(width * height * 4)
        for i, idx in enumerate(raw[: width * height]):
            r, g, b, a = pal[idx] if idx < len(pal) else (0, 0, 0, 255)
            rgba[i * 4 : i * 4 + 4] = bytes((r, g, b, a))
        return Image.frombytes("RGBA", (width, height), bytes(rgba))

    raise ValueError(f"Format GXT belum didukung: 0x{tex_format:08X}")


def parse_gxt_size(data: bytes, offset: int) -> int | None:
    if offset + 32 > len(data):
        return None
    magic, _, tex_count, header_size, data_size, _, _, _ = struct.unpack_from("<4sIIIIIII", data, offset)
    if magic != b"GXT\x00" or tex_count == 0 or tex_count > 1024 or header_size < 32 or data_size == 0:
        return None
    total_size = header_size + data_size
    return total_size if offset + total_size <= len(data) else None


def detect_and_decompress(chunk: bytes) -> tuple[bytes, str]:
    """Mengembalikan (data_hasil_dekompresi, tipe_kompresi)."""
    if len(chunk) >= 2 and chunk[0] == 0x78 and chunk[1] in (0x01, 0x5E, 0x9C, 0xDA):
        try:
            return zlib.decompress(chunk), "zlib"
        except zlib.error:
            pass

    if HAS_LZ4 and chunk.startswith(b"\x04\x22\x4d\x18"):
        try:
            return lz4.frame.decompress(chunk), "lz4_frame"
        except Exception:
            pass

    if HAS_LZ4 and len(chunk) > 8:
        uncomp_size = struct.unpack_from("<I", chunk, 0)[0]
        if 32 <= uncomp_size <= 64 * 1024 * 1024:
            try:
                return lz4.block.decompress(chunk[4:], uncompressed_size=uncomp_size), "lz4_block"
            except Exception:
                pass

    return chunk, "none"


def process_gxt_blob(gxt_data: bytes, base_name: str, gxt_dir: str, png_dir: str) -> list[dict]:
    """Menyimpan .gxt asli ke gxt_dir, merender .png ke png_dir, dan mengembalikan metadata sub-tekstur."""
    if len(gxt_data) < 0x20 or gxt_data[:4] != b"GXT\x00":
        return []

    gxt_filename = f"{base_name}.gxt"
    with open(os.path.join(gxt_dir, gxt_filename), "wb") as gf:
        gf.write(gxt_data)

    _, _, tex_count, header_size, data_size, p4_count, p8_count, _ = struct.unpack_from(
        "<4sIIIIIII", gxt_data, 0
    )
    palette_bytes_total = (p4_count * 64) + (p8_count * 1024)
    palette_offset = header_size + data_size - palette_bytes_total
    palettes = gxt_data[palette_offset : header_size + data_size] if palette_bytes_total > 0 else b""

    sub_textures = []
    for i in range(tex_count):
        info_off = 0x20 + (i * 0x20)
        data_offset, tex_size, palette_idx, _, tex_type, tex_format, width, height, _, _ = struct.unpack_from(
            "<IIIIIIHHBB", gxt_data, info_off
        )
        sub_pal = palettes[palette_idx * 1024 :] if (tex_format & 0xFF000000) == FMT_P8_ABGR else b""
        tex_blob = gxt_data[data_offset : data_offset + tex_size]

        suffix = f"_{i}" if tex_count > 1 else ""
        png_filename = f"{base_name}{suffix}.png"
        png_path = os.path.join(png_dir, png_filename)

        try:
            img = decode_texture(tex_blob, width, height, tex_type, tex_format, sub_pal)
            img.save(png_path)
            print(f"  [OK] {png_filename} ({width}x{height}, fmt=0x{tex_format:08X})")
            sub_textures.append({
                "sub_index": i,
                "png_file": f"png/{png_filename}",
                "data_offset": data_offset,
                "tex_size": tex_size,
                "tex_type": tex_type,
                "tex_format": tex_format,
                "width": width,
                "height": height,
            })
        except Exception as e:
            print(f"  [ERR] {png_filename}: {e}")

    return sub_textures


def unpack_wad_with_manifest(wad_path: str, out_dir: str | None = None):
    if not os.path.isfile(wad_path):
        print(f"Error: File tidak ditemukan -> {wad_path}")
        return

    abs_wad = os.path.abspath(wad_path)
    base_name = os.path.splitext(os.path.basename(wad_path))[0]
    work_dir = out_dir or f"{base_name}_unpacked"
    gxt_dir = os.path.join(work_dir, "gxt_orig")
    png_dir = os.path.join(work_dir, "png")

    os.makedirs(gxt_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    with open(abs_wad, "rb") as f:
        wad_data = f.read()

    manifest = {
        "source_wad": abs_wad,
        "source_filename": os.path.basename(wad_path),
        "wad_size": len(wad_data),
        "container_type": "UNKNOWN",
        "entries": [],
    }

    # --- MODE 1: Arsip AGAR (Spike Chunsoft / Danganronpa) ---
    if wad_data.startswith(b"AGAR"):
        manifest["container_type"] = "AGAR"
        _, ver_maj, ver_min, header_size, file_count = struct.unpack_from("<4sIIII", wad_data, 0)
        manifest["agar_header"] = {
            "version_major": ver_maj,
            "version_minor": ver_min,
            "header_size": header_size,
            "file_count": file_count,
        }

        cursor = 20
        raw_entries = []
        for idx in range(file_count):
            name_len = struct.unpack_from("<I", wad_data, cursor)[0]
            cursor += 4
            name = wad_data[cursor : cursor + name_len].decode("utf-8", errors="ignore").strip("\x00")
            cursor += name_len
            file_size, file_offset = struct.unpack_from("<QQ", wad_data, cursor)
            cursor += 16
            raw_entries.append((idx, name, file_offset, file_size))

        data_base = max(cursor, header_size)
        manifest["agar_header"]["data_base"] = data_base

        for idx, name, rel_offset, size in raw_entries:
            abs_off = data_base + rel_offset
            raw_chunk = wad_data[abs_off : abs_off + size]
            decompressed, comp_type = detect_and_decompress(raw_chunk)

            if name.lower().endswith(".gxt") or decompressed.startswith(b"GXT\x00"):
                safe_base = os.path.splitext(name.replace("/", "_").replace("\\", "_"))[0]
                subs = process_gxt_blob(decompressed, safe_base, gxt_dir, png_dir)
                manifest["entries"].append({
                    "entry_index": idx,
                    "internal_name": name,
                    "gxt_file": f"gxt_orig/{safe_base}.gxt",
                    "orig_rel_offset": rel_offset,
                    "orig_abs_offset": abs_off,
                    "orig_packed_size": size,
                    "compression": comp_type,
                    "textures": subs,
                })

    # --- MODE 2: RAW / Stream Scan (PhyreEngine & WAD Umum) ---
    else:
        manifest["container_type"] = "RAW"
        # 2A. Scan GXT mentah
        pos = 0
        raw_idx = 0
        while True:
            idx = wad_data.find(b"GXT\x00", pos)
            if idx == -1:
                break
            total_size = parse_gxt_size(wad_data, idx)
            if total_size:
                base = f"raw_tex_{raw_idx:04d}"
                subs = process_gxt_blob(wad_data[idx : idx + total_size], base, gxt_dir, png_dir)
                manifest["entries"].append({
                    "entry_index": raw_idx,
                    "gxt_file": f"gxt_orig/{base}.gxt",
                    "orig_abs_offset": idx,
                    "orig_packed_size": total_size,
                    "compression": "none",
                    "textures": subs,
                })
                raw_idx += 1
                pos = idx + total_size
            else:
                pos = idx + 4

        # 2B. Scan blok zlib terkompresi yang berisi GXT
        zlib_headers = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")
        pos = 0
        z_idx = 0
        while pos < len(wad_data) - 6:
            hits = [wad_data.find(h, pos) for h in zlib_headers]
            valid = [h for h in hits if h != -1]
            if not valid:
                break
            idx = min(valid)
            try:
                dobj = zlib.decompressobj()
                out = dobj.decompress(wad_data[idx:]) + dobj.flush()
                consumed = len(wad_data[idx:]) - len(dobj.unused_data)
                if len(out) >= 32 and consumed > 4:
                    # Cari GXT di dalam blok zlib hasil dekompresi
                    g_pos = 0
                    g_sub = 0
                    while True:
                        g_idx = out.find(b"GXT\x00", g_pos)
                        if g_idx == -1:
                            break
                        g_size = parse_gxt_size(out, g_idx)
                        if g_size:
                            base = f"zlib_{z_idx:04d}_{g_sub:02d}"
                            subs = process_gxt_blob(out[g_idx : g_idx + g_size], base, gxt_dir, png_dir)
                            manifest["entries"].append({
                                "entry_index": f"z_{z_idx}_{g_sub}",
                                "gxt_file": f"gxt_orig/{base}.gxt",
                                "orig_abs_offset": idx,
                                "orig_packed_size": consumed,
                                "inner_gxt_offset": g_idx,
                                "inner_gxt_size": g_size,
                                "uncompressed_block_size": len(out),
                                "compression": "zlib",
                                "textures": subs,
                            })
                            g_sub += 1
                            g_pos = g_idx + g_size
                        else:
                            g_pos = g_idx + 4
                    z_idx += 1
                    pos = idx + consumed
                    continue
            except zlib.error:
                pass
            pos = idx + 1

    manifest_path = os.path.join(work_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    total_png = sum(len(e["textures"]) for e in manifest["entries"])
    print(f"\nSelesai Unpack [{manifest['container_type']}]:")
    print(f"  - Folder kerja : {work_dir}/")
    print(f"  - Manifest JSON: {manifest_path}")
    print(f"  - Total PNG    : {total_png} file siap edit di '{png_dir}/'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unpack .wad_psp2 ke PNG + manifest.json untuk batch repack.")
    parser.add_argument("wad_file", help="Path ke file .wad_psp2")
    parser.add_argument("-o", "--output", help="Nama folder output (default: <nama_wad>_unpacked)")
    args = parser.parse_args()
    unpack_wad_with_manifest(args.wad_file, args.output)
