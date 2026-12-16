import struct
import os
import json
import sys

def repack_wad_psp2(extracted_dir, output_wad):
    manifest_path = os.path.join(extracted_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        print("Error: manifest.json tidak ditemukan!")
        return

    with open(manifest_path, "r", encoding="utf-8") as mf:
        manifest = json.load(mf)

    with open(output_wad, "wb") as out_f:
        for entry in manifest:
            asset_path = os.path.join(extracted_dir, entry["filename"])
            with open(asset_path, "rb") as af:
                payload = af.read()

            # Tulis ulang header 32-byte dengan ukuran data terbaru
            header_prefix = struct.pack("<HHI", entry["tag"], entry["flags"], len(payload))
            raw_name = bytes.fromhex(entry["raw_name_hex"])
            out_f.write(header_prefix + raw_name)

            # Tulis data aset
            out_f.write(payload)

            # Tambahkan padding 0x00 hingga kelipatan 16-byte
            remainder = out_f.tell() % 16
            if remainder != 0:
                out_f.write(b"\x00" * (16 - remainder))

    print(f"Berhasil dikemas ulang menjadi '{output_wad}'.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Penggunaan: python repack_wad.py <folder_extracted> <output.wad_psp2>")
    else:
        repack_wad_psp2(sys.argv[1], sys.argv[2])
