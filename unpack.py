import struct
import os
import json
import sys

def unpack_wad_psp2(wad_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    manifest = []

    with open(wad_path, "rb") as f:
        file_size = os.path.getsize(wad_path)
        index = 0

        while f.tell() < file_size:
            offset = f.tell()
            header = f.read(32)
            if len(header) < 32:
                break

            # Format Header GoW WAD (Little-Endian):
            # 2 byte tag (uint16), 2 byte flags (uint16), 4 byte size (uint32), 24 byte nama aset
            tag, flags, data_size = struct.unpack("<HHI", header[:8])
            raw_name = header[8:32]
            clean_name = raw_name.split(b"\x00")[0].decode("ascii", errors="ignore").strip()

            # Validasi akhir stream jika menemui padding kosong
            if tag == 0 and data_size == 0:
                break

            # Baca payload aset
            payload = f.read(data_size)

            # Penamaan file output agar urutan tetap terjaga
            safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in clean_name)
            if not safe_name:
                safe_name = "unnamed"
            out_filename = f"{index:04d}_tag{tag}_{safe_name}.bin"
            out_filepath = os.path.join(output_dir, out_filename)

            with open(out_filepath, "wb") as out_f:
                out_f.write(payload)

            # Simpan metadata untuk keperluan repack
            manifest.append({
                "index": index,
                "filename": out_filename,
                "tag": tag,
                "flags": flags,
                "raw_name_hex": raw_name.hex(),
                "original_size": data_size
            })

            # Alignment 16-byte (standar arsitektur PS Vita / ARM)
            remainder = f.tell() % 16
            if remainder != 0:
                pad_len = 16 - remainder
                f.seek(pad_len, os.SEEK_CUR)

            index += 1

    # Simpan manifest.json sebagai peta struktur
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(f"Selesai! {index} aset diekstrak ke folder '{output_dir}'.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Penggunaan: python unpack_wad.py <nama_file.wad_psp2>")
    else:
        input_file = sys.argv[1]
        out_folder = os.path.splitext(input_file)[0] + "_extracted"
        unpack_wad_psp2(input_file, out_folder)
