# Avisos e atribuições

**Amadeus Editor**
Copyright (C) 2026 VenonSabio (Caio Nazareth)

Este programa é software livre: você pode redistribuí-lo e/ou modificá-lo sob os termos da
GNU General Public License, versão 3 ou (a seu critério) qualquer versão posterior, publicada
pela Free Software Foundation. Este programa é distribuído na esperança de ser útil, mas SEM
QUALQUER GARANTIA. Veja o arquivo LICENSE.

## Requisito de atribuição

Redistribuições e trabalhos derivados devem manter visível o crédito ao autor original:
"Amadeus Editor — criado por VenonSabio (Caio Nazareth)" (no "Sobre" do programa e na documentação),
conforme a seção 7(b) da GPL-3.0.

## Componentes de terceiros

| Componente | Uso | Licença |
|---|---|---|
| FFmpeg (build BtbN win64-gpl-shared) | decodificação/codificação de vídeo e áudio, NVENC/NVDEC | GPL-3.0 (build com x264/x265) |
| Symphonia | decodificação de áudio | MPL-2.0 |
| image, resvg / tiny-skia | imagens e SVG | MIT / Apache-2.0 / MPL-2.0 |
| serde, rayon, parking_lot, lru, lz4_flex, uuid, chrono | infraestrutura | MIT / Apache-2.0 |
| faster-whisper (sidecar opcional) | transcrição local | MIT |
| Demucs (sidecar opcional) | separação de voz/música | MIT |

A lista completa das dependências Rust está em `Cargo.lock`.
