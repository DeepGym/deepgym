import { GlobalRegistrator } from '@happy-dom/global-registrator';

// Component tests render into happy-dom. Register it before anything imports react-dom or motion,
// and tell React this is a test so it flushes work inside act().
GlobalRegistrator.register({ url: 'http://localhost/' });
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

// A failed matcher prints what it received. Printed in full, an element drags its whole page along:
// bun spends a minute on that and then lets the check pass, so `expect(element).toBeNull()` could
// not fail. Print the element's own tag instead.
Object.defineProperty(Node.prototype, Symbol.for('nodejs.util.inspect.custom'), {
  value(this: Node) {
    if (!(this instanceof Element)) return this.nodeName;
    const attributes = [...this.attributes].map(({ name, value }) => ` ${name}="${value}"`);
    return `<${this.localName}${attributes.join('')}>`;
  },
});

// Finish animations at once. happy-dom also leaves a cancelled animation's rejection unhandled,
// which would fail whichever test is running.
const { MotionGlobalConfig } = await import('motion/react');
MotionGlobalConfig.skipAnimations = true;
