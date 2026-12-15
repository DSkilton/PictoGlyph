import React from 'react';
import {createRoot} from 'react-dom/client';
import App from './App.jsx';
import '../../src/styles.css';
import './portal.css';

createRoot(document.getElementById('root')).render(<React.StrictMode><App/></React.StrictMode>);
