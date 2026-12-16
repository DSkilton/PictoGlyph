import React,{useEffect,useState} from 'react';
import {api} from './api.js';

const modes={login:'Sign in',register:'Request academic access',verify:'Verify academic email',resend:'Resend verification code',requestReset:'Request password reset',reset:'Reset password'};

export default function AuthScreen({signedIn}) {
    const [mode,setMode]=useState('login'),[email,setEmail]=useState(''),[name,setName]=useState(''),[password,setPassword]=useState(''),[code,setCode]=useState('');
    const [busy,setBusy]=useState(false),[error,setError]=useState(''),[message,setMessage]=useState(''),[registrationMode,setRegistrationMode]=useState(null);
    useEffect(()=>{const controller=new AbortController();api.capabilities(controller.signal).then(result=>{if(!controller.signal.aborted)setRegistrationMode(result.registrationMode);}).catch(()=>{if(!controller.signal.aborted)setRegistrationMode('disabled');});return()=>controller.abort();},[]);
    const invitation=registrationMode==='invitation';
    const availableModes=registrationMode==='email'?Object.keys(modes):invitation?['login','register']:['login'];
    function switchMode(value) {setMode(value);setPassword('');setCode('');setError('');setMessage('');}
    async function submit(event) {
        event.preventDefault();setBusy(true);setError('');setMessage('');
        try {
            if (mode==='login') {await api.login(email,password);setPassword('');await signedIn();}
            if (mode==='register') {await api.register({email,displayName:name,password,...(invitation?{invitationCode:code}:{})});setPassword('');setCode('');setMode(invitation?'login':'verify');setMessage(invitation?'Invitation verified. Manual account approval is still required.':'If your institution is eligible, a verification code will be emailed to you. Manual approval is still required.');}
            if (mode==='verify') {await api.verify(code);setCode('');setMode('login');setMessage('Email verified. Please wait for account approval before signing in.');}
            if (mode==='resend') {await api.resend(email);setMessage('If your account is eligible, a new code will be sent.');}
            if (mode==='requestReset') {await api.requestReset(email);setMode('reset');setMessage('If your account is eligible, a reset code will be sent.');}
            if (mode==='reset') {await api.reset(code,password);setPassword('');setCode('');setMode('login');setMessage('Password updated. Sign in with your new passphrase.');}
        } catch(e) {setError(e.message);} finally {setBusy(false);}
    }
    const needsEmail=['login','register','resend','requestReset'].includes(mode);
    const needsPassword=['login','register','reset'].includes(mode);
    return <section className="portal-panel"><h2>{modes[mode]}</h2><p>Explore and enrich ancient writing-system metadata with traceable academic evidence.</p><p className="portal-notice">Access is restricted to approved institutions. Email verification does not establish specialist expertise or automatically grant access.</p>
        {registrationMode==='disabled'&&<p className="portal-notice">New account registration and password recovery are not currently available.</p>}
        {invitation&&<p className="portal-notice">Invitation-only preview. Request a code from the project operator; it must be delivered to your exact approved academic mailbox. Automatic password recovery is not yet available.</p>}
        <form className="portal-form" onSubmit={submit}>
            {needsEmail&&<label>Academic email<input type="email" autoComplete="username" maxLength={254} required value={email} onChange={e=>setEmail(e.target.value)}/></label>}
            {mode==='register'&&<label>Display name<input autoComplete="name" required maxLength={200} value={name} onChange={e=>setName(e.target.value)}/></label>}
            {mode==='register'&&invitation&&<label>Academic invitation code<input autoComplete="one-time-code" required minLength={43} maxLength={43} value={code} onChange={e=>setCode(e.target.value)}/></label>}
            {['verify','reset'].includes(mode)&&<label>Email verification code<input autoComplete="one-time-code" required minLength={43} maxLength={43} value={code} onChange={e=>setCode(e.target.value)}/></label>}
            {needsPassword&&<label>Passphrase<input type="password" autoComplete={mode==='login'?'current-password':'new-password'} required minLength={mode==='login'?undefined:12} maxLength={72} value={password} onChange={e=>setPassword(e.target.value)}/>{mode!=='login'&&<small>At least 12 characters, no more than 72 UTF-8 bytes.</small>}</label>}
            {error&&<p role="alert" className="error">{error}</p>}{message&&<p role="status">{message}</p>}
            <button className="portal-primary" disabled={busy}>{busy?'Working…':modes[mode]}</button>
        </form>
        <div className="portal-actions portal-auth-actions">{Object.entries(modes).filter(([key])=>key!==mode&&availableModes.includes(key)).map(([key,title])=><button type="button" key={key} disabled={busy} onClick={()=>switchMode(key)}>{title}</button>)}</div>
    </section>;
}
