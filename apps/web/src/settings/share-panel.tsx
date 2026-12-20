import { useState } from 'react';

function CopyCommand({ value }: { value: string }) {
  const [note, setNote] = useState('');
  return <div><pre className="compute-command"><code>{value}</code></pre>
    <button className="button button-secondary" type="button" onClick={async () => {
      try { await navigator.clipboard.writeText(value); setNote('Copied.'); }
      catch { setNote('Select and copy the command above.'); }
    }}>Copy command</button> <span role="status">{note}</span></div>;
}

export function SharePanel() {
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
  const [port, setPort] = useState(loopback && window.location.port && !import.meta.env.DEV ? window.location.port : '8000');
  const [destination, setDestination] = useState('');
  const valid = /^[1-9][0-9]{0,4}$/.test(port) && Number(port) <= 65535;
  // Never interpolate shell syntax into copyable commands. SSH host aliases are also supported.
  const validHost = /^(?:[a-zA-Z0-9_][a-zA-Z0-9._-]{0,63}@)?[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$/.test(destination);
  return <section className="panel" aria-labelledby="share-title">
    <h2 id="share-title">Access ModelForge over your tailnet</h2>
    <p>ModelForge and your data stay on the training machine. No SSH worker enrollment is needed.</p>
    <label>Controller port <input type="text" inputMode="numeric" value={port} onChange={e => setPort(e.target.value)} /></label>
    {!valid && <p role="alert">Use the port printed by the ModelForge launcher, between 1 and 65535.</p>}
    <details><summary>Watch progress from a phone or laptop (private HTTPS)</summary>
      <p>In a second terminal on the training host, run the command below. It shares only recent run states and steps with devices signed in as your Tailscale user. It cannot export data, start jobs or edit settings.</p>
      {valid && <CopyCommand key={port} value={'modelforge share --port ' + port} />}
      <p>Open the HTTPS address printed by Tailscale. Leave the terminal open; press Ctrl+C to stop sharing. Tagged nodes and existing Serve or Funnel setups are not changed. This screen does not probe or enable sharing.</p>
      <p>Using WSL with Tailscale on Windows? Run the command in a Windows environment with ModelForge installed, after confirming Windows can reach the controller on loopback. Otherwise use the SSH option below.</p>
    </details>
    <details><summary>Use the full dashboard from another computer (SSH tunnel)</summary>
      <p>On the viewing computer, connect over an existing SSH login to the training machine. SSH must reach the same loopback port as ModelForge. Use the trusted hostname and verify its SSH host key on first use.</p>
      <label>SSH destination <input value={destination} placeholder="user@gpu-box" onChange={e => setDestination(e.target.value)} /></label>
      {destination && !validHost && <p role="alert">Enter an SSH hostname or user@hostname, without options or spaces.</p>}
      {valid && validHost && <CopyCommand key={destination + ':' + port} value={'ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:' + port + ' ' + destination} />}
      <p>After SSH connects, open <code>http://127.0.0.1:18080</code> on that computer. This loopback address is a browser secure context. Close the tunnel with Ctrl+C. No public URL is created.</p>
    </details>
  </section>;
}
