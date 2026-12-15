# Amadeus Editor

**Editor de vídeo profissional, gratuito e de código aberto, escrito em Rust, com IA local.**

Criado por **VenonSabio (Caio Nazareth)**.

> Amadeus Editor está em desenvolvimento ativo. Este README descreve o estado real do código.
> Veja [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) para saber o que já funciona e foi testado,
> e [ROADMAP.md](ROADMAP.md) para o plano completo.

## Objetivos

- 100% gratuito, sem assinaturas, sem recursos bloqueados.
- Código aberto (GPL-3.0-or-later).
- Rápido e leve: núcleo nativo em Rust, processamento paralelo, decodificação e codificação por GPU (NVDEC/NVENC, D3D11VA) via FFmpeg.
- Timeline profissional, efeitos, cor, áudio, texto e templates editáveis.
- **Amadeus AI**: transcrição, legendas automáticas, cortes inteligentes, reenquadramento e assistente que edita o projeto de verdade, tudo executando localmente.

## Arquitetura

Workspace Cargo com crates separados:

| Crate | Responsabilidade |
|---|---|
| `amadeus-core` | Modelo do projeto, keyframes, operações de edição (overwrite/insert, split, ripple, roll, slip, slide, velocidade e speed ramp, freeze frame, nest, multicam), undo/redo, salvamento atômico, histórico de versões, autosave e recuperação após crash |
| `amadeus-media` | Probe e decodificação (FFmpeg com GPU para vídeo; Symphonia para áudio; image/resvg para imagens e SVG), caches limitados por memória, waveforms, proxies |
| `amadeus-render` | Compositor, efeitos, transições, texto, correção de cor, LUTs, scopes |
| `amadeus-audio` | Mixer, efeitos de áudio (EQ, compressor, limiter, gate, reverb, delay, redução de ruído...), time-stretch, LUFS, reprodução em tempo real |
| `amadeus-export` | Exportação (H.264/HEVC/AV1/ProRes/VP9, NVENC), GIF, sequências de imagem, fila de renderização, legendas SRT/VTT/ASS |
| `amadeus-ai` | Amadeus AI: transcrição, análise, smart cut, legendas, reenquadramento, estabilização, auto editor e assistente |
| `amadeus-app` | Interface gráfica |

## Compilando

Requisitos: Rust estável (MSVC no Windows), e um build *shared* do FFmpeg 8.x com headers
e bibliotecas de importação (por exemplo os builds `win64-gpl-shared-8.1` do projeto BtbN/FFmpeg-Builds),
além do `libclang` para o bindgen.

```
third_party/ffmpeg/         (include/, lib/, bin/)
third_party/libclang/...    (libclang.dll)
```

O arquivo `.cargo/config.toml` aponta `FFMPEG_DIR` e `LIBCLANG_PATH` para essas pastas.

```
cargo test --workspace
cargo run --release -p amadeus-app
```

## Licença e créditos

Amadeus Editor © 2026 **VenonSabio (Caio Nazareth)**.

Distribuído sob a **GNU General Public License v3.0 ou posterior** — veja [LICENSE](LICENSE).
Você pode usar, estudar, modificar e redistribuir, desde que mantenha esta licença e os créditos
ao autor original (veja [AUTHORS.md](AUTHORS.md) e [NOTICE.md](NOTICE.md)).

Bibliotecas de terceiros e suas licenças estão listadas em [NOTICE.md](NOTICE.md).
