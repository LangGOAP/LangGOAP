// LangGOAP landing — theme switch, nav state, scroll reveal, code tabs, copy-to-clipboard.
// Same design as the Integrallis vectors and models landings.

document.addEventListener('DOMContentLoaded', () => {
  // Syntax highlighting: the bundled highlight.js is a self-contained IIFE that
  // auto-highlights every `pre code.hljs[data-lang]` element when it loads — no call needed here.

  // ---- Theme toggle (persisted; defaults to system preference) ----------
  const root = document.documentElement;
  const toggle = document.getElementById('theme-toggle');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      root.setAttribute('data-theme', next);
      try {
        localStorage.setItem('langgoap-theme', next);
      } catch (e) {
        /* ignore */
      }
    });
  }

  // ---- Nav scroll state -------------------------------------------------
  const nav = document.querySelector('.nav');
  const onScroll = () => nav.classList.toggle('scrolled', window.pageYOffset > 40);
  onScroll();
  window.addEventListener('scroll', onScroll, { passive: true });

  // ---- Smooth anchor scroll --------------------------------------------
  document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
    anchor.addEventListener('click', function (e) {
      const target = document.querySelector(this.getAttribute('href'));
      if (target) {
        e.preventDefault();
        const top = target.getBoundingClientRect().top + window.pageYOffset - 76;
        window.scrollTo({ top, behavior: 'smooth' });
      }
    });
  });

  // ---- Scroll reveal ----------------------------------------------------
  const revealEls = document.querySelectorAll('.reveal');
  const reveal = () => {
    const h = window.innerHeight;
    revealEls.forEach((el) => {
      if (el.getBoundingClientRect().top < h - 110) el.classList.add('visible');
    });
  };
  reveal();
  let ticking = false;
  window.addEventListener(
    'scroll',
    () => {
      if (!ticking) {
        window.requestAnimationFrame(() => {
          reveal();
          ticking = false;
        });
        ticking = true;
      }
    },
    { passive: true }
  );

  // ---- Code-showcase tabs -------------------------------------------------
  const codeTabs = document.querySelectorAll('.code-tab');
  const codePanels = document.querySelectorAll('.code-panel');
  codeTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const key = tab.dataset.code;
      codeTabs.forEach((t) => t.classList.toggle('active', t === tab));
      codePanels.forEach((p) => p.classList.toggle('active', p.dataset.code === key));
    });
  });

  // ---- Video: a poster until play, then YouTube's privacy-enhanced player ----
  // Nothing loads from YouTube until a visitor presses play.
  document.querySelectorAll('.video-frame[data-youtube]').forEach((frame) => {
    const id = frame.dataset.youtube;
    const button = frame.querySelector('.video-play');
    if (!id || !button) return;
    document.querySelectorAll('[data-youtube-link]').forEach((a) => {
      a.href = `https://www.youtube.com/watch?v=${id}`;
      a.hidden = false;
    });
    button.addEventListener('click', () => {
      const iframe = document.createElement('iframe');
      iframe.src = `https://www.youtube-nocookie.com/embed/${id}?autoplay=1&rel=0`;
      iframe.title = button.getAttribute('aria-label').replace(/^Play /, '');
      iframe.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
      iframe.allowFullscreen = true;
      button.replaceWith(iframe);
    });
  });

  // ---- Intro video drawer ------------------------------------------------
  const teaser = document.getElementById('intro-video-teaser');
  const drawer = document.getElementById('intro-video-drawer');
  const hasVideo = !!(drawer && drawer.querySelector('.video-frame[data-youtube]:not([data-youtube=""])'));
  if (!hasVideo) {
    // No video published yet: offer nothing that would not play.
    if (teaser) teaser.hidden = true;
    document.querySelectorAll('[data-open-video]').forEach((b) => (b.hidden = true));
  }
  if (teaser && drawer && hasVideo) {
    const frame = drawer.querySelector('.video-frame');
    const poster = frame && frame.querySelector('.video-play');
    const setOpen = (open) => {
      drawer.classList.toggle('open', open);
      drawer.setAttribute('aria-hidden', String(!open));
      drawer.inert = !open;
      teaser.setAttribute('aria-expanded', String(open));
      teaser.classList.toggle('drawer-open', open);
      // Closing stops playback: the player goes, the poster comes back.
      const player = frame && frame.querySelector('iframe');
      if (!open && player && poster) player.replaceWith(poster);
    };
    teaser.addEventListener('click', () => setOpen(!drawer.classList.contains('open')));
    document.querySelectorAll('[data-open-video]').forEach((b) => b.addEventListener('click', () => setOpen(true)));
    document.getElementById('intro-video-close').addEventListener('click', () => {
      setOpen(false);
      teaser.focus();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && drawer.classList.contains('open')) {
        setOpen(false);
        teaser.focus();
      }
    });
  }

  // ---- Install commands (package-manager tabs) -------------------------
  const COORDS = {
    pip: 'pip install -U langgoap',
    uv: 'uv add langgoap',
    poetry: 'poetry add langgoap',
  };
  // Package-manager tabs are the .install-tab buttons that carry a data-target.
  const tabs = document.querySelectorAll('.install-tab[data-target]');
  const cmdText = document.getElementById('install-text');
  const cmdPrompt = document.getElementById('install-prompt');
  const copyBtn = document.getElementById('install-copy');
  let current = 'pip';

  const renderCmd = (key) => {
    const c = COORDS[key];
    if (!c) return;
    current = key;
    if (cmdText) cmdText.textContent = c;
    if (cmdPrompt) cmdPrompt.style.display = '';
  };
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      renderCmd(tab.dataset.target);
    });
  });
  if (copyBtn) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(COORDS[current]).then(() => {
        copyBtn.classList.add('copied');
        setTimeout(() => copyBtn.classList.remove('copied'), 1500);
      });
    });
  }
});
