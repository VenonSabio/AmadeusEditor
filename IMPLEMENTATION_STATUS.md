# Estado da implementação

Legenda: ⬜ Não iniciada · 🟨 Em desenvolvimento · 🟦 Implementada · 🟩 Testada (testes automatizados passando) · ✅ Validada (usada de ponta a ponta no app)

Regra: nada é marcado como 🟩/✅ sem testes reais.

_Atualizado: 2026-12-15_

## amadeus-core
| Funcionalidade | Estado |
|---|---|
| Modelo de projeto (sequências, tracks, clipes, mídia, efeitos, texto, multicam) + JSON | 🟩 |
| Keyframes (linear, hold, ease) e integração para speed ramp | 🟩 |
| Overwrite / insert, split, blade em todas as tracks | 🟩 |
| Ripple delete, fechar gaps | 🟩 |
| Trim início/fim (com limites da mídia), roll, slip, slide | 🟩 |
| Mover clipes entre tracks, duplicar, agrupar, link A/V | 🟩 |
| Velocidade, speed ramp, reverse, freeze frame | 🟩 |
| Nested sequence, multicam (criar/trocar ângulo) | 🟩 |
| Snapping | 🟩 |
| Undo/redo (snapshots LZ4), interações longas como 1 passo | 🟩 |
| Salvar atômico, histórico de versões, autosave e recuperação | 🟩 |
| Reconectar mídia offline, consolidar mídia | 🟦 |

## amadeus-media
| Funcionalidade | Estado |
|---|---|
| Áudio (Symphonia) com seek preciso, cache em blocos, resampling sinc | 🟩 |
| Imagens raster e SVG | 🟩 |
| Waveforms com cache em disco | 🟩 |
| Vídeo via FFmpeg 8.1 com GPU | 🟨 |
| Proxies | 🟨 |

## amadeus-render — 🟨 em desenvolvimento
## amadeus-audio — 🟨 em desenvolvimento
## amadeus-export — 🟨 em desenvolvimento
## amadeus-ai — 🟨 em desenvolvimento
## amadeus-app (interface) — ⬜
## Templates, plugins, instalador — ⬜
