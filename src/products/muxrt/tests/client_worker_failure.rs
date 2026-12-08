#[test]
fn service_client_retains_failure_boundary() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    use muxrt::InputChunk;
    use serde_json::json;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("service.sock");
    let listener = UnixListener::bind(&path)?;
    let server = std::thread::spawn(move || -> anyhow::Result<()> {
        let (mut connection, _) = listener.accept()?;
        let mut command = String::new();
        BufReader::new(&connection).read_line(&mut command)?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&command)?["append_input"],
            "stream"
        );
        writeln!(
            connection,
            "{}",
            json!({"error_kind":"worker_failure","error":"worker exited",
            "last_boundary_next_sequence":3,"unconfirmed_input_sequence":3})
        )?;
        Ok(())
    });
    let client = muxrt::Client(path);
    let error = client
        .append_input(
            "stream",
            &InputChunk {
                sequence: 3,
                end: true,
                data: json!(1),
            },
        )
        .unwrap_err();
    let receipt = error.downcast::<muxrt::WorkerFailure>()?.response;
    assert_eq!(receipt["last_boundary_next_sequence"], 3);
    assert_eq!(receipt["unconfirmed_input_sequence"], 3);
    server.join().unwrap()
}
