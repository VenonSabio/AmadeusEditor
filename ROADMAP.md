# Amadeus Editor — Plano de desenvolvimento

Prioridades: **P0** = necessário para um editor utilizável · **P1** = nível profissional · **P2** = diferenciais / futuro.
O estado real de cada item fica em [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Fase 1 — Fundação (em andamento)
- P0 Workspace Rust modular (core, media, render, audio, export, ai, app).
- P0 Modelo de projeto serializável, keyframes, undo/redo por snapshot, salvamento atômico, versões, autosave, recuperação.
- P0 Operações de timeline: overwrite/insert, split/blade, ripple delete, trim, roll, slip, slide, mover entre tracks, duplicar, agrupar, link A/V, velocidade, speed ramp, reverse, freeze frame, nested sequence, multicam, markers, snapping.
- P0 Mídia: FFmpeg 8.1 com GPU (NVDEC/D3D11VA, NVENC), áudio Symphonia, imagens/SVG, caches limitados por memória, waveforms.

## Fase 2 — Motores (em andamento, em paralelo)
- P0 Compositor: tracks, transform, crop, fit, blend modes, opacidade, fades, camadas de ajuste, sequências aninhadas, transições.
- P0 Texto: fontes do sistema e importadas (TTF/OTF), contorno, sombra, glow, gradiente, fundo, animações, karaokê.
- P0 Efeitos: blur, glow, bloom, VHS, grain, glitch, RGB split, aberração cromática, distorções, vinheta, partículas, camera shake, zoom, chroma key, máscaras animadas, correção de cor, curvas, LUTs, scopes.
- P0 Áudio: mixer, volume/pan com keyframes, fades, crossfade, EQ, compressor, limiter, gate, reverb, delay, pitch, time-stretch, redução de ruído, LUFS, reprodução em tempo real.
- P0 Exportação: MP4/MOV/MKV/WebM/GIF/sequências, H.264/HEVC/AV1/ProRes/VP9, NVENC, presets por plataforma, fila de renderização, legendas SRT/VTT/ASS.

## Fase 3 — Interface (próximo)
- P0 Janela principal com painéis acopláveis: Mídia, Preview, Timeline, Inspector, Efeitos, Mixer, Cor, Texto, Templates, Amadeus AI, Exportar.
- P0 Timeline virtualizada com miniaturas e waveforms, ferramentas (seleção, blade, ripple, roll, slip, slide), zoom, snapping, keyframes.
- P0 Preview com sincronia áudio/vídeo, J/K/L, in/out, resolução de preview.
- P1 Atalhos configuráveis, command palette, busca global, workspaces, tema escuro, escala de interface.

## Fase 4 — Amadeus AI (em andamento)
- P0 Transcrição local (faster-whisper/GPU), legendas automáticas com estilos, remoção de silêncios, smart cut.
- P1 Detecção de cenas, beats, melhores momentos, auto reframe 9:16, estabilização, tracking, ducking, separação voz/música.
- P1 Auto Editor (pipeline completo gerando timeline editável) e Assistente (comandos em linguagem natural que executam ações reais; Ollama opcional).

## Fase 5 — Templates e conteúdo
- P1 Biblioteca de templates editáveis (YouTube, Gaming, Shorts/Reels/TikTok, Cinematográfico, Marketing, Motion graphics), importação/exportação de pacotes.
- P1 Presets de efeitos e de exportação, projetos de exemplo.

## Fase 6 — Desempenho
- P1 Proxies automáticos, cache de render da timeline, pré-busca de frames, decodificação por GPU.
- P2 Compositor na GPU (wgpu) para efeitos pesados.

## Fase 7 — Extensibilidade
- P1 Sistema de plugins (efeitos, transições, áudio, ferramentas de IA, templates) e documentação para desenvolvedores.
- P2 Scripts, hospedagem de plugins VST3/CLAP.

## Fase 8 — Entrega
- P0 Ícone e identidade visual, instalador Windows, manual do usuário.
- P2 Atualizações automáticas, builds Linux/macOS.

## Fase 9 — Qualidade contínua
- Testes automatizados por crate, testes de integração com projetos grandes (muitas tracks, efeitos, transições), correção de bugs, otimização.
