# Estado da implementação

Legenda: ⬜ Não iniciada · 🟨 Em desenvolvimento · 🟦 Implementada (sem teste automatizado) · 🟩 Testada (testes automatizados passando) · ✅ Validada (usada de ponta a ponta no app)

Regra: nada é marcado como 🟩/✅ sem testes reais. Total atual: **176 testes automatizados passando** (core 23, media 13, render 48, audio 30, export 15, ai 43, mais 4 de media sem FFmpeg).

_Atualizado: 2026-12-15_

## amadeus-core — modelo e edição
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
| Primeiro vídeo numa sequência vazia adota resolução/fps do clipe | 🟩 |
| Reconectar mídia offline, consolidar mídia | 🟦 |

## amadeus-media — decodificação
| Funcionalidade | Estado |
|---|---|
| Áudio (Symphonia) com seek preciso, cache em blocos, resampling sinc, edit list AAC | 🟩 |
| Imagens raster e SVG | 🟩 |
| Waveforms com cache em disco | 🟩 |
| Vídeo via FFmpeg 8.1: seek exato por quadro, VFR, 10-bit, rotação | 🟩 |
| Decodificação por GPU (CUDA / D3D11VA) com fallback para CPU | 🟩 |
| Proxies (NVENC, cancelável) | 🟩 (motor) · ⬜ (botão na interface) |

## amadeus-render — composição e efeitos
| Funcionalidade | Estado |
|---|---|
| Compositor: tracks, transformações, recorte, 13 modos de mesclagem, fades | 🟩 |
| Camadas de ajuste, sequências aninhadas, multicâmera | 🟩 |
| Texto: fontes do sistema e importadas (TTF/OTF), contorno, sombra, brilho, gradiente, fundo, quebra de linha | 🟩 |
| 11 animações de texto + destaque de palavra (karaokê) | 🟩 |
| 19 transições (dissolve, wipe, iris, push, zoom, spin, glitch, cubo 3D, flip 3D…) | 🟩 |
| 62 efeitos (desfoque, luz, estilizar, distorção, partículas, chroma key, máscaras, cor) | 🟩 |
| Correção de cor, lift/gamma/gain, curvas, HSL, LUT .cube (trilinear/tetraédrica) | 🟩 |
| Scopes: histograma, waveform, parade RGB, vectorscope | 🟩 (motor) · ⬜ (painel) |
| 12 presets de efeitos + 6 looks | 🟩 |
| Renderização na GPU | ⬜ (hoje: CPU multithread com rayon) |

## amadeus-audio
| Funcionalidade | Estado |
|---|---|
| Mixer com amostra exata: volume/pan/fades/keyframes, mute/solo, crossfade, aninhadas | 🟩 |
| 20 efeitos (EQ, compressor, limiter, gate, expander, de-esser, reverb, delay, chorus, flanger, phaser, distorção, bitcrusher, pitch shift, estéreo, bass boost, rumble, redução de ruído, voice enhance) | 🟩 |
| Time stretch WSOLA (velocidade sem mudar o tom) | 🟩 |
| LUFS (BS.1770), true peak, silêncios, BPM/batidas, ducking automático | 🟩 |
| Reprodução no dispositivo (WASAPI via cpal) com relógio compensado, shuttle J/K/L | 🟩 |
| VST3 | ⬜ |

## amadeus-export
| Funcionalidade | Estado |
|---|---|
| MP4/MOV/MKV/WebM com H.264, HEVC, AV1, ProRes, VP9 (NVENC primeiro, CPU como reserva) | 🟩 |
| GIF, sequências PNG/JPG, WAV/MP3/AAC/FLAC/Opus | 🟩 |
| 15 presets (YouTube, TikTok/Reels/Shorts, Instagram, X, ProRes, arquivo…) + estimativa de tamanho | 🟩 |
| Fila de renderização em segundo plano com cancelamento, ETA e fps | 🟩 |
| Legendas SRT/VTT/ASS (ler e escrever) | 🟩 (motor) · 🟨 (importar no app) |
| Exportação pelo app e pela linha de comando (`--export`) | ✅ testada com o projeto demo (1080p h264_nvenc + AAC) |
| Two-pass | ⬜ (aceito, mas sempre passada única) |

## amadeus-ai — Amadeus AI (local)
| Funcionalidade | Estado |
|---|---|
| Jobs em segundo plano com progresso, cancelamento e cache em disco | 🟩 |
| Detecção de hardware (GPU/VRAM/RAM) e escolha do modelo | 🟩 |
| Transcrição com faster-whisper na GPU (sidecar Python), palavras com tempo | 🟩 (testado com áudio real) |
| Silêncios, cenas, movimento, batidas, momentos, palavras de preenchimento, repetições, takes ruins | 🟩 |
| Estabilização, rastreamento, reenquadramento automático (9:16, 1:1, 4:5) | 🟩 (quadros sintéticos) · ⬜ (validação em vídeo real) |
| Separação voz/música (Demucs na GPU) | 🟩 |
| Smart cut, legendas (6 estilos), punch-ins, música na batida, ducking, short, montagem, look | 🟩 |
| Auto Editor (pipeline completo → nova sequência editável) | 🟩 |
| Assistente: regras PT/EN (32 frases testadas) + Ollama opcional | 🟩 · Ollama sem modelo instalado |
| Painel no app (plano → executar como 1 passo de desfazer) | 🟦 (plano verificado na interface; execução real ainda não rodada pela interface) |
| Whisper em Rust puro (candle) | ⬜ |

## amadeus-app — interface
| Funcionalidade | Estado |
|---|---|
| Janela com painéis encaixáveis (Mídia, Efeitos, Preview, Timeline, Inspector, Amadeus AI, Exportar, Mixer, Histórico) | ✅ |
| Importar arquivos/pastas (arrastar do Windows, diálogo), bins, busca, filtros | 🟦 |
| Timeline: ferramentas, trims, lâmina, marcadores, zoom, miniaturas, waveforms | ✅ (visual) · 🟦 (interação) |
| Preview renderizado em segundo plano, arrastar para mover | ✅ |
| Inspector com keyframes, texto, efeitos, curvas | ✅ (visual) |
| Atalhos, paleta de comandos (Ctrl+K), histórico, autosave e recuperação | 🟦 |
| Modo `--snapshot` (captura da janela para testes) e `--demo` | ✅ |
| Painéis de Cor (rodas/curvas) e Scopes dedicados | ⬜ |
| Biblioteca de templates: 29 templates editáveis em 6 categorias (YouTube, Gaming, Shorts 9:16, Cinematográfico, Marketing, Motion Graphics), campos editáveis, prévia renderizada | ✅ testado (todos inserem, renderizam e passam na checagem da sequência) |
| Salvar seleção como template, importar/exportar `.amtpl` | ✅ testado (ida e volta por arquivo) · 🟦 interação na interface |
| IA sem janela: `--import vídeo --ai-run "pedido" --save` | ✅ testado em vídeo real de 2:30 (190 legendas + cortes em 33 s) |
| Exportação em release: demo 1080p30 a 31,5 fps (NVENC) | ✅ medido |

## Atualização de 16/12/2026
| Funcionalidade | Estado |
|---|---|
| Correção do travamento em vídeos longos (MKV): o índice de quadros-chave do Matroska só é lido no 1º salto; o decodificador decodificava tudo até o ponto. Salto no episódio de DBS (23 min): 2.400 ms → ~50 ms | ✅ medido (`--bench-decode`) |
| Interface com projeto de 23 min + 586 clipes: 2–3 ms por quadro; preview 101 ms/quadro em média ao pular pela timeline | ✅ medido (`--bench`) |
| IA no episódio inteiro (23 min): 6 min de análise, 90 pausas removidas, 406 legendas | ✅ testado |
| Prompt livre: ações genéricas (texto, qualquer efeito da biblioteca, cor/preto e branco, volume, fade, marcador) para o modelo local e para as regras | ✅ testado (regras + JSON de modelo → timeline) · 🟦 com modelo real: precisa baixar um modelo pelo botão do painel |
| Botão de baixar/iniciar o modelo local (Ollama) com progresso e Parar | 🟦 implementado, não executado (o download é do usuário) |
| Botão "⏹ Parar" para a IA (análise, interpretação e download) | ✅ (o cancelamento mata o processo Python) · 🟦 clique na interface |
| Confirmar antes de sair do app, criar projeto novo ou abrir outro (salvar / sair sem salvar / cancelar) | ✅ testado na janela (`--ask-quit`) |
| Projeto novo só com V1 e A1 (trilhas novas são criadas quando precisa) | ✅ |
| Comprimir vídeo (estilo HandBrake): 7 predefinições, RF, tamanho final em MB, resolução, fps, codec H.264/H.265/AV1, GPU, velocidade, áudio, lote | ✅ testado (`--compress`: 60 s de DBS 1080p, H.265 RF 28 a 85 fps; 720p a 155 fps) |
| Caminho rápido de exportação (vídeo sem efeitos vai direto do decodificador ao encoder) | ✅ (45 → 85 fps em 1080p) |
| Tela inicial, barra de ferramentas com botões nomeados, ícones nas abas, projetos recentes | ✅ testado na janela |
| Ícone próprio (original, `tools/make_icon.py`) na janela e no .exe | ✅ |

## Ainda não iniciado
Sistema de plugins, painel de legendas, motion tracking na interface, instalador, ícone final, manual, atualizações.
