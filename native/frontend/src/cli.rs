use std::collections::HashSet;

pub const USAGE: &str = "usage: rattle-dynamo HOST_PORT[,PORT] HTTP_PORT MODEL ASSETS_DIR [INDEX INSTANCE [--crtc|--peer|--adaptive-routing]] [--qwen3-tools]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexMode {
    Crtc,
    Peer,
    Adaptive,
}

#[derive(Debug, PartialEq)]
pub enum Target<'a> {
    Direct(u16),
    Indexed {
        binary: &'a str,
        instance: u32,
        ports: Vec<u16>,
        mode: IndexMode,
    },
}

pub struct Args<'a> {
    pub target: Target<'a>,
    pub http_port: u16,
    pub model: &'a str,
    pub assets: &'a str,
    pub tools: bool,
}

pub fn parse(args: &[String]) -> Option<Args<'_>> {
    let [hosts, http, model, assets, tail @ ..] = args else {
        return None;
    };
    let mut route = tail;
    let mut tools = false;
    let mut mode = None;
    loop {
        let (flag, rest) = match route {
            [flag, rest @ ..] if flag.starts_with("--") => (flag, rest),
            [rest @ .., flag] if flag.starts_with("--") => (flag, rest),
            _ => break,
        };
        match flag.as_str() {
            "--qwen3-tools" if !tools => tools = true,
            "--crtc" if mode.is_none() => mode = Some(IndexMode::Crtc),
            "--peer" if mode.is_none() => mode = Some(IndexMode::Peer),
            "--adaptive-routing" if mode.is_none() => mode = Some(IndexMode::Adaptive),
            _ => return None,
        }
        route = rest;
    }
    let ports = hosts
        .split(',')
        .map(|port| port.parse::<u16>().ok())
        .collect::<Option<Vec<_>>>()?;
    if !(1..=32).contains(&ports.len())
        || ports.contains(&0)
        || ports.iter().collect::<HashSet<_>>().len() != ports.len()
    {
        return None;
    }
    let target = match route {
        [] if ports.len() == 1 && mode.is_none() => Target::Direct(ports[0]),
        [binary, instance] if !binary.is_empty() => {
            let instance = instance.parse::<u32>().ok().filter(|&i| i > 0)?;
            Target::Indexed {
                binary,
                instance,
                ports,
                mode: mode.unwrap_or(IndexMode::Crtc),
            }
        }
        _ => return None,
    };
    Some(Args {
        target,
        http_port: http.parse().ok()?,
        model,
        assets,
        tools,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(ports: &str, tail: &str) -> Vec<String> {
        [ports, "9021", "model", "tokenizer path"]
            .into_iter()
            .chain(tail.split_whitespace())
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn direct_and_default_crtc_with_optional_tools() {
        for tail in ["", "--qwen3-tools"] {
            let argv = args("9011", tail);
            let cfg = parse(&argv).unwrap();
            assert_eq!(cfg.target, Target::Direct(9011));
            assert_eq!(cfg.tools, !tail.is_empty());
        }
        for tail in [
            "route 11",
            "route 11 --qwen3-tools",
            "--qwen3-tools route 11",
        ] {
            let argv = args("9011,9012", tail);
            let cfg = parse(&argv).unwrap();
            assert_eq!(
                cfg.target,
                Target::Indexed {
                    binary: "route",
                    instance: 11,
                    ports: vec![9011, 9012],
                    mode: IndexMode::Crtc,
                }
            );
            assert_eq!(cfg.tools, tail.contains("--qwen3-tools"));
            assert_eq!(
                (cfg.http_port, cfg.model, cfg.assets),
                (9021, "model", "tokenizer path")
            );
        }
    }

    #[test]
    fn crtc_alias_requires_an_index_and_combines_with_tools() {
        for tail in [
            "route 11 --crtc",
            "--crtc route 11",
            "--qwen3-tools --crtc route 11",
            "--crtc --qwen3-tools route 11",
            "--qwen3-tools route 11 --crtc",
            "--crtc route 11 --qwen3-tools",
            "route 11 --crtc --qwen3-tools",
            "route 11 --qwen3-tools --crtc",
        ] {
            let argv = args("9011,9012", tail);
            let cfg = parse(&argv).unwrap();
            assert_eq!(
                cfg.target,
                Target::Indexed {
                    binary: "route",
                    instance: 11,
                    ports: vec![9011, 9012],
                    mode: IndexMode::Crtc,
                },
                "{tail}"
            );
            assert_eq!(cfg.tools, tail.contains("--qwen3-tools"), "{tail}");
        }
        for tail in ["--crtc", "--qwen3-tools --crtc", "--crtc --qwen3-tools"] {
            assert!(parse(&args("9011", tail)).is_none(), "{tail}");
        }
    }

    #[test]
    fn peer_is_an_index_mode_and_combines_with_tools() {
        for tail in ["route 11 --peer", "--peer --qwen3-tools route 11"] {
            let argv = args("9011,9012", tail);
            let cfg = parse(&argv).unwrap();
            assert_eq!(
                cfg.target,
                Target::Indexed {
                    binary: "route",
                    instance: 11,
                    ports: vec![9011, 9012],
                    mode: IndexMode::Peer,
                },
                "{tail}"
            );
            assert_eq!(cfg.tools, tail.contains("--qwen3-tools"), "{tail}");
        }
        assert!(parse(&args("9011", "--peer")).is_none());
    }

    #[test]
    fn adaptive_routing_requires_an_index_and_combines_with_tools() {
        for (hosts, tail, ports) in [
            ("9011", "route 11 --adaptive-routing", vec![9011]),
            (
                "9011,9012",
                "--adaptive-routing --qwen3-tools route 11",
                vec![9011, 9012],
            ),
        ] {
            let argv = args(hosts, tail);
            let cfg = parse(&argv).unwrap();
            assert_eq!(
                cfg.target,
                Target::Indexed {
                    binary: "route",
                    instance: 11,
                    ports,
                    mode: IndexMode::Adaptive,
                }
            );
            assert_eq!(cfg.tools, tail.contains("--qwen3-tools"), "{tail}");
        }
        assert!(parse(&args("9011", "--adaptive-routing")).is_none());
    }

    #[test]
    fn no_implicit_fallback_or_repeated_flags() {
        for tail in [
            "",
            "--qwen3-tools",
            "route",
            "route 0",
            "route 4294967296",
            "--qwen3-tools --qwen3-tools 1",
            "route 11 --qwen3-tools --qwen3-tools",
            "--qwen3-tools route 11 --crtc --qwen3-tools",
            "route 11 --crtc --crtc",
            "--crtc route 11 --qwen3-tools --crtc",
            "--peer route 11 --peer",
            "--crtc route 11 --peer",
            "--peer route 11 --crtc",
            "--adaptive-routing route 11 --adaptive-routing",
            "--adaptive-routing route 11 --peer",
            "--crtc route 11 --adaptive-routing",
            "route --crtc 11",
            "route 11 --live",
            "--unknown 1",
        ] {
            assert!(parse(&args("9011,9012", tail)).is_none(), "{tail}");
        }
        for ports in ["9011,9011", "0", "65536", "9011,"] {
            assert!(parse(&args(ports, "route 11")).is_none(), "{ports}");
        }
    }
}
