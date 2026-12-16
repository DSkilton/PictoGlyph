import React, {useState} from 'react';

function ImageContent({src, alt, large, unavailable}) {
    const [failed, setFailed] = useState(false);
    return !src || failed ? <span className="muted">{unavailable}</span> : <img src={src} alt={alt} loading={large ? 'eager' : 'lazy'} onError={() => setFailed(true)} />;
}

export default function SignImage({src, alt, large = false, unavailable = 'Crop unavailable'}) {
    return <div className={large ? 'crop large' : 'crop'}><ImageContent key={src || ''} src={src} alt={alt} large={large} unavailable={unavailable} /></div>;
}
