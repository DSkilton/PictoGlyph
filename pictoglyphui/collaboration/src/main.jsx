import React,{useMemo,useState} from 'react';
import {createRoot} from 'react-dom/client';
import App from './App.jsx';
import {createDemoClient} from './demoClient.js';
import '../../src/styles.css';
import './portal.css';

function Portal() {
    const [demo,setDemo]=useState(false);
    const client=useMemo(()=>demo?createDemoClient():undefined,[demo]);
    return <App key={demo?'demo':'live'} previewClient={client} demo={demo} openDemo={demo?undefined:()=>setDemo(true)} exitDemo={() => setDemo(false)}/>;
}

createRoot(document.getElementById('root')).render(<React.StrictMode><Portal/></React.StrictMode>);
