//! Narrow source-shape CI gates for model-family trust boundaries.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{
    Attribute, Expr, ExprCall, ExprMethodCall, ExprStruct, Fields, GenericArgument, ImplItemFn,
    Item, ItemFn, ItemImpl, ItemMod, ItemUse, Member, Meta, PathArguments, ReturnType, Token, Type,
    Visibility,
};

fn models_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models")
}

#[derive(Default)]
pub(super) struct ProductionSyntax {
    identifiers: BTreeSet<String>,
    calls: BTreeSet<String>,
    methods: BTreeSet<String>,
    unsafe_impl_traits: BTreeSet<String>,
    seq2seq_step_evidence: Vec<bool>,
    provider_name_parses: BTreeSet<String>,
    environment_access: BTreeSet<String>,
    package_digests: BTreeSet<String>,
    model_id_literals: BTreeSet<String>,
    architecture_literals: BTreeSet<String>,
    descriptor_updates: BTreeSet<String>,
    block_stack_none: bool,
    creates_request_output_pack: bool,
}

impl ProductionSyntax {
    pub(super) fn collect(path: &Path) -> Self {
        let file = parse_source(path);
        let mut syntax = Self::default();
        syntax.visit_file(&file);
        syntax
    }

    pub(super) fn references_identifier(&self, identifier: &str) -> bool {
        self.identifiers.contains(identifier)
    }

    pub(super) fn calls_or_invokes_method(&self, function: &str) -> bool {
        self.calls.contains(function) || self.methods.contains(function)
    }

    pub(super) fn has_unsafe_impl_for(&self, trait_name: &str) -> bool {
        self.unsafe_impl_traits.contains(trait_name)
    }

    fn file_architecture_overrides(&self) -> BTreeSet<&str> {
        // The forced aligner is an auxiliary pack, not a file ASR family.
        self.identifiers
            .iter()
            .filter(|name| {
                name.ends_with("_GGML_ARCHITECTURE_ID")
                    && name.as_str() != "QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID"
            })
            .chain(&self.architecture_literals)
            .filter(|name| name.as_str() != "QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID")
            .map(String::as_str)
            .collect()
    }

    fn parses_provider_names(&self) -> bool {
        !self.provider_name_parses.is_empty()
    }
}

impl<'ast> Visit<'ast> for ProductionSyntax {
    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !is_test_only(&node.attrs) {
            let name = node.ident.to_string();
            if (name.ends_with("MODEL_ID") || name.ends_with("MODEL_ID_HINT"))
                && let Expr::Lit(value) = node.expr.as_ref()
                && let syn::Lit::Str(value) = &value.lit
            {
                self.model_id_literals.insert(value.value());
            }
            visit::visit_item_const(self, node);
        }
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_static(self, node);
        }
    }

    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_mod(self, node);
        }
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_fn(self, node);
        }
    }

    fn visit_item_impl(&mut self, node: &'ast ItemImpl) {
        if !is_test_only(&node.attrs) {
            if node.unsafety.is_some()
                && let Some((trait_path, _)) = &node.trait_
                && let Some(trait_name) = trait_path.segments.last()
            {
                self.unsafe_impl_traits.insert(trait_name.ident.to_string());
            }
            if let Some((path, _)) = &node.trait_
                && path
                    .segments
                    .last()
                    .is_some_and(|part| part.ident == "Seq2SeqGreedyDecodeStepExecutor")
            {
                self.seq2seq_step_evidence.push(node.items.iter().any(|item| {
                    matches!(item, syn::ImplItem::Fn(method)
                        if method.sig.ident == "take_compute_evidence" && !is_test_only(&method.attrs))
                }));
            }
            visit::visit_item_impl(self, node);
        }
    }

    fn visit_item_use(&mut self, node: &'ast ItemUse) {
        fn imports_environment(tree: &syn::UseTree, in_std: bool) -> bool {
            match tree {
                syn::UseTree::Path(path) => {
                    (in_std && path.ident == "env")
                        || imports_environment(&path.tree, in_std || path.ident == "std")
                }
                syn::UseTree::Name(name) => in_std && name.ident == "env",
                syn::UseTree::Rename(name) => in_std && name.ident == "env",
                syn::UseTree::Group(group) => group
                    .items
                    .iter()
                    .any(|item| imports_environment(item, in_std)),
                syn::UseTree::Glob(_) => false,
            }
        }
        fn architecture_imports(tree: &syn::UseTree, output: &mut BTreeSet<String>) {
            match tree {
                syn::UseTree::Path(path) => architecture_imports(&path.tree, output),
                syn::UseTree::Name(name)
                    if name.ident.to_string().ends_with("_GGML_ARCHITECTURE_ID") =>
                {
                    output.insert(name.ident.to_string());
                }
                syn::UseTree::Rename(name)
                    if name.ident.to_string().ends_with("_GGML_ARCHITECTURE_ID") =>
                {
                    output.insert(name.ident.to_string());
                }
                syn::UseTree::Group(group) => group
                    .items
                    .iter()
                    .for_each(|item| architecture_imports(item, output)),
                _ => {}
            }
        }
        if !is_test_only(&node.attrs) {
            if imports_environment(&node.tree, false) {
                self.environment_access.insert("std::env import".into());
            }
            architecture_imports(&node.tree, &mut self.architecture_literals);
        }
        // Other imports do not prove a contract or primitive is used.
    }

    fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
        if !is_test_only(&node.attrs) {
            visit::visit_impl_item_fn(self, node);
        }
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        if path.segments.iter().any(|segment| segment.ident == "env")
            && path.segments.last().is_some_and(|last| {
                matches!(
                    last.ident.to_string().as_str(),
                    "var" | "var_os" | "vars" | "vars_os"
                )
            })
        {
            self.environment_access
                .insert("environment function".into());
        }
        self.identifiers.extend(
            path.segments
                .iter()
                .map(|segment| segment.ident.to_string()),
        );
        visit::visit_path(self, path);
    }

    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(function) = node.func.as_ref()
            && let Some(last) = function.path.segments.last()
        {
            self.calls.insert(last.ident.to_string());
            if function
                .path
                .segments
                .iter()
                .any(|segment| segment.ident == "env")
                && matches!(
                    last.ident.to_string().as_str(),
                    "var" | "var_os" | "vars" | "vars_os"
                )
            {
                self.environment_access.insert(last.ident.to_string());
            }
            if last.ident == "create"
                && function
                    .path
                    .segments
                    .iter()
                    .any(|segment| segment.ident == "File")
                && node.args.iter().any(expr_is_request_output_pack)
            {
                self.creates_request_output_pack = true;
            }
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
        let subject = policy_subject(&node.expr);
        if matches!(
            subject.as_deref(),
            Some("model_architecture" | "model_id" | "provider_name" | "backend_name")
        ) {
            for arm in &node.arms {
                let mut record = |pat: &syn::Pat| {
                    if let syn::Pat::Lit(value) = pat
                        && let syn::Lit::Str(value) = &value.lit
                    {
                        match subject.as_deref() {
                            Some("model_architecture") => {
                                self.architecture_literals.insert(value.value());
                            }
                            Some("model_id") => {
                                self.model_id_literals.insert(value.value());
                            }
                            Some("provider_name" | "backend_name")
                                if is_provider_label(&value.value()) =>
                            {
                                self.provider_name_parses.insert(value.value());
                            }
                            _ => {}
                        }
                    }
                };
                match &arm.pat {
                    syn::Pat::Or(or) => or.cases.iter().for_each(record),
                    pat => record(pat),
                }
            }
        }
        visit::visit_expr_match(self, node);
    }

    fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
        if matches!(node.op, syn::BinOp::Eq(_) | syn::BinOp::Ne(_)) {
            for (subject, literal) in [(&node.left, &node.right), (&node.right, &node.left)] {
                let Expr::Lit(value) = literal.as_ref() else {
                    continue;
                };
                let syn::Lit::Str(value) = &value.lit else {
                    continue;
                };
                match policy_subject(subject).as_deref() {
                    Some("model_architecture") => {
                        self.architecture_literals.insert(value.value());
                    }
                    Some("model_id") => {
                        self.model_id_literals.insert(value.value());
                    }
                    Some("provider_name" | "backend_name") if is_provider_label(&value.value()) => {
                        self.provider_name_parses.insert(value.value());
                    }
                    _ => {}
                }
            }
        }
        visit::visit_expr_binary(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        self.methods.insert(node.method.to_string());
        if matches!(
            node.method.to_string().as_str(),
            "contains" | "starts_with" | "ends_with" | "eq_ignore_ascii_case"
        ) {
            for argument in &node.args {
                if let Expr::Lit(literal) = argument
                    && let syn::Lit::Str(value) = &literal.lit
                    && is_provider_label(&value.value())
                {
                    self.provider_name_parses.insert(value.value());
                }
            }
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_lit_str(&mut self, node: &'ast syn::LitStr) {
        let value = node.value();
        let digest = value.strip_prefix("sha256:").unwrap_or(&value);
        if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            self.package_digests.insert(value);
        }
    }

    fn visit_expr_macro(&mut self, node: &'ast syn::ExprMacro) {
        if node.mac.path.is_ident("env") || node.mac.path.is_ident("option_env") {
            self.environment_access.insert("environment macro".into());
        }
        if node.mac.path.is_ident("matches") {
            use syn::parse::Parser;
            let parse = |input: syn::parse::ParseStream<'_>| {
                let subject: Expr = input.parse()?;
                input.parse::<Token![,]>()?;
                let pattern = syn::Pat::parse_multi_with_leading_vert(input)?;
                if input.peek(Token![if]) {
                    input.parse::<Token![if]>()?;
                    let _: Expr = input.parse()?;
                }
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                }
                Ok((subject, pattern))
            };
            if let Ok((subject, pattern)) = parse.parse2(node.mac.tokens.clone()) {
                let subject_name = policy_subject(&subject);
                let mut record = |pattern: &syn::Pat| {
                    if let syn::Pat::Lit(value) = pattern
                        && let syn::Lit::Str(value) = &value.lit
                    {
                        match subject_name.as_deref() {
                            Some("model_id") => {
                                self.model_id_literals.insert(value.value());
                            }
                            Some("provider_name" | "backend_name")
                                if is_provider_label(&value.value()) =>
                            {
                                self.provider_name_parses.insert(value.value());
                            }
                            _ => {}
                        }
                    }
                };
                match &pattern {
                    syn::Pat::Or(or) => or.cases.iter().for_each(record),
                    pat => record(pat),
                }
            }
        }
        // Macro bodies are opaque to syn's expression visitor. Inspect their
        // token stream as well so a matches! arm cannot hide a pack digest.
        let tokens = node.mac.tokens.to_string();
        if ["env :: var", "env :: vars"]
            .iter()
            .any(|needle| tokens.contains(needle))
        {
            self.environment_access
                .insert("environment function in macro".into());
        }
        for word in tokens.split(|character: char| !character.is_ascii_hexdigit()) {
            if word.len() == 64 {
                self.package_digests.insert(word.to_owned());
            }
        }
        visit::visit_expr_macro(self, node);
    }

    fn visit_expr_struct(&mut self, node: &'ast ExprStruct) {
        for field in &node.fields {
            if matches!(&field.member, Member::Named(name) if name == "model_id")
                && let Expr::Lit(value) = &field.expr
                && let syn::Lit::Str(value) = &value.lit
            {
                self.model_id_literals.insert(value.value());
            }
        }
        if node.rest.is_some()
            && let Some(part) = node.path.segments.last()
            && matches!(
                part.ident.to_string().as_str(),
                "OpenAsrArchitectureDescriptor" | "OpenAsrExecutionContract"
            )
        {
            self.descriptor_updates.insert(part.ident.to_string());
        }
        self.block_stack_none |= node.fields.iter().any(|field| {
            matches!(&field.member, Member::Named(name) if name == "block_stack")
                && matches!(&field.expr, Expr::Path(path) if path.path.is_ident("None"))
        });
        visit::visit_expr_struct(self, node);
    }
}

fn policy_subject(expr: &Expr) -> Option<String> {
    let name = match expr {
        Expr::Path(path) => path.path.get_ident()?,
        Expr::Field(field) => match &field.member {
            Member::Named(name) => name,
            Member::Unnamed(_) => return None,
        },
        Expr::MethodCall(call)
            if matches!(
                call.method.to_string().as_str(),
                "as_str" | "as_ref" | "trim"
            ) =>
        {
            return policy_subject(&call.receiver);
        }
        Expr::MethodCall(call) => &call.method,
        Expr::Reference(reference) => return policy_subject(&reference.expr),
        Expr::Paren(paren) => return policy_subject(&paren.expr),
        _ => return None,
    };
    Some(name.to_string())
}

fn is_provider_label(label: &str) -> bool {
    matches!(
        label.to_ascii_lowercase().as_str(),
        "cpu" | "gpu" | "metal" | "hip" | "rocm" | "cuda" | "nvidia" | "vulkan"
    )
}

fn expr_is_request_output_pack(expr: &Expr) -> bool {
    match expr {
        Expr::Reference(reference) => expr_is_request_output_pack(&reference.expr),
        Expr::Field(field) => {
            matches!(&field.member, Member::Named(name) if name == "output_pack")
                && matches!(field.base.as_ref(), Expr::Path(path) if path.path.is_ident("request"))
        }
        _ => false,
    }
}

pub(super) fn is_test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attribute| {
        if attribute.path().is_ident("test") {
            return true;
        }
        if !attribute.path().is_ident("cfg") {
            return false;
        }
        let Meta::List(list) = &attribute.meta else {
            return false;
        };
        list.parse_args::<Meta>()
            .is_ok_and(|predicate| cfg_predicate_is_test_only(&predicate))
    })
}

fn cfg_predicate_is_test_only(predicate: &Meta) -> bool {
    match predicate {
        Meta::Path(path) => path.is_ident("test"),
        Meta::NameValue(value) => {
            value.path.is_ident("feature")
                && matches!(
                    &value.value,
                    Expr::Lit(literal)
                        if matches!(&literal.lit, syn::Lit::Str(feature) if feature.value() == "testing")
                )
        }
        Meta::List(list) if list.path.is_ident("all") || list.path.is_ident("any") => {
            let Ok(children) =
                list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            else {
                return false;
            };
            if list.path.is_ident("all") {
                children.iter().any(cfg_predicate_is_test_only)
            } else {
                !children.is_empty() && children.iter().all(cfg_predicate_is_test_only)
            }
        }
        Meta::List(_) => false,
    }
}

// The consolidated source audit walks the production source tree once. Cache
// its parsed files so checks over overlapping module trees reuse the same AST.
thread_local! {
    static SOURCE_PATHS: Vec<PathBuf> = {
        let mut paths = Vec::new();
        walk_sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut paths);
        paths.sort();
        paths
    };
    static SYNTAX: RefCell<HashMap<PathBuf, Rc<syn::File>>> = RefCell::default();
}

fn walk_sources(root: &Path, output: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(root).expect("read source directory") {
        let path = entry.expect("read source entry").path();
        if path.is_dir() {
            walk_sources(&path, output);
        } else if path.extension().and_then(|value| value.to_str()) == Some("rs") {
            output.push(path);
        }
    }
}

pub(super) fn rust_files_below(root: &Path, output: &mut Vec<PathBuf>) {
    let production = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    if root.starts_with(production) {
        SOURCE_PATHS.with(|paths| {
            output.extend(paths.iter().filter(|path| path.starts_with(root)).cloned());
        });
    } else {
        walk_sources(root, output);
    }
}

pub(super) fn parse_source(path: &Path) -> Rc<syn::File> {
    SYNTAX.with_borrow_mut(|files| {
        Rc::clone(files.entry(path.to_path_buf()).or_insert_with(|| {
            let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
                panic!("read production source {}: {error}", path.display())
            });
            Rc::new(syn::parse_file(&source).unwrap_or_else(|error| {
                panic!("parse production source {}: {error}", path.display())
            }))
        }))
    })
}

// Follow module declarations rather than guessing which files are test fixtures by name.
struct FamilyImports {
    directory: PathBuf,
    path_attr_directory: PathBuf,
    depth: usize,
    inside_models: bool,
    model_roots: BTreeSet<String>,
    paths: Vec<Vec<String>>,
    targets: BTreeSet<String>,
    files: BTreeSet<PathBuf>,
}

impl FamilyImports {
    fn new(directory: PathBuf, depth: usize, inside_models: bool) -> Self {
        Self {
            path_attr_directory: directory.clone(),
            directory,
            depth,
            inside_models,
            model_roots: BTreeSet::new(),
            paths: Vec::new(),
            targets: BTreeSet::new(),
            files: BTreeSet::new(),
        }
    }

    fn finish(mut self) -> BTreeSet<String> {
        // Module imports are visible even above their declaration.
        for path in std::mem::take(&mut self.paths) {
            self.record(&path, None);
        }
        self.targets
    }

    fn record(&mut self, path: &[String], alias: Option<String>) {
        let path = match path {
            [head, tail @ ..] if head == "self" => tail,
            _ => path,
        };
        let parents = path.iter().take_while(|part| *part == "super").count();
        let tail = if self.inside_models && parents > 0 && parents + 1 == self.depth {
            &path[parents..]
        } else if matches!(path, [root, models, ..] if root == "crate" && models == "models") {
            &path[2..]
        } else if parents > 0
            && parents == self.depth
            && path.get(parents).is_some_and(|s| s == "models")
        {
            &path[parents + 1..]
        } else if path
            .first()
            .is_some_and(|root| self.model_roots.contains(root))
        {
            &path[1..]
        } else {
            return;
        };
        if let Some(target) = tail.first().filter(|name| *name != "self") {
            self.targets.insert(target.clone());
        } else if let Some(alias) = alias {
            self.model_roots.insert(alias);
        }
    }

    fn import(&mut self, prefix: &mut Vec<String>, tree: &syn::UseTree) {
        use syn::UseTree;
        match tree {
            UseTree::Path(path) => {
                prefix.push(path.ident.to_string());
                self.import(prefix, &path.tree);
                prefix.pop();
            }
            UseTree::Group(group) => {
                for item in &group.items {
                    self.import(prefix, item);
                }
            }
            UseTree::Name(_) | UseTree::Rename(_) | UseTree::Glob(_) => {
                let (name, alias) = match tree {
                    UseTree::Name(item) => {
                        let name = item.ident.to_string();
                        let alias = if name == "self" {
                            prefix.last().cloned()
                        } else {
                            Some(name.clone())
                        };
                        (name, alias)
                    }
                    UseTree::Rename(item) => {
                        (item.ident.to_string(), Some(item.rename.to_string()))
                    }
                    _ => ("*".into(), None),
                };
                prefix.push(name);
                if alias.is_some() {
                    self.record(prefix, alias);
                }
                self.paths.push(prefix.clone());
                prefix.pop();
            }
        }
    }
}

macro_rules! production_only {
    ($($method:ident: $ty:ident),* $(,)?) => {$(
        fn $method(&mut self, node: &'ast syn::$ty) {
            if !is_test_only(&node.attrs) {
                visit::$method(self, node);
            }
        }
    )*};
}

impl<'ast> Visit<'ast> for FamilyImports {
    production_only!(
        visit_file: File, visit_item_fn: ItemFn, visit_item_impl: ItemImpl,
        visit_impl_item_fn: ImplItemFn, visit_impl_item_const: ImplItemConst,
        visit_impl_item_type: ImplItemType, visit_trait_item_fn: TraitItemFn,
        visit_trait_item_const: TraitItemConst, visit_trait_item_type: TraitItemType,
        visit_expr_block: ExprBlock, visit_local: Local, visit_item_const: ItemConst,
        visit_item_static: ItemStatic, visit_item_type: ItemType, visit_item_macro: ItemMacro,
        visit_item_struct: ItemStruct, visit_item_enum: ItemEnum, visit_item_trait: ItemTrait,
        visit_expr_call: ExprCall, visit_expr_method_call: ExprMethodCall, visit_expr_if: ExprIf,
        visit_expr_path: ExprPath, visit_expr_struct: ExprStruct, visit_expr_macro: ExprMacro,
        visit_field: Field, visit_variant: Variant, visit_arm: Arm,
    );

    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if is_test_only(&node.attrs) {
            return;
        }
        let dir = self.directory.join(node.ident.to_string());
        let mut child = Self::new(dir.clone(), self.depth + 1, self.inside_models);
        if node.content.is_some() {
            visit::visit_item_mod(&mut child, node);
        } else {
            let override_path = node.attrs.iter().find_map(|attr| {
                if attr.path().is_ident("path")
                    && let Meta::NameValue(value) = &attr.meta
                    && let Expr::Lit(lit) = &value.value
                    && let syn::Lit::Str(name) = &lit.lit
                {
                    Some(self.path_attr_directory.join(name.value()))
                } else {
                    None
                }
            });
            let path = if let Some(path) = override_path {
                child.directory = path.parent().unwrap().to_owned();
                path
            } else {
                let sibling = dir.with_extension("rs");
                if sibling.is_file() {
                    sibling
                } else {
                    dir.join("mod.rs")
                }
            };
            child.path_attr_directory = path.parent().unwrap().to_owned();
            child.files.insert(path.clone());
            child.visit_file(&parse_source(&path));
        }
        self.files.extend(std::mem::take(&mut child.files));
        self.targets.extend(child.finish());
    }

    fn visit_item_use(&mut self, node: &'ast syn::ItemUse) {
        if !is_test_only(&node.attrs) {
            self.import(&mut Vec::new(), &node.tree);
        }
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        if path.segments.len() > 1 {
            let parts: Vec<_> = path.segments.iter().map(|s| s.ident.to_string()).collect();
            self.paths.push(parts);
        }
        visit::visit_path(self, path);
    }
}

const PRIVATE_FAMILY_EDGES: &[(&str, &str)] = &[];

fn concrete_model_families(root: &Path, models: &syn::File) -> BTreeSet<String> {
    // Family modules have dedicated roots. Legacy shared modules (including
    // ones with submodules) must not be mistaken for concrete families.
    models
        .items
        .iter()
        .filter_map(|item| {
            let syn::Item::Mod(module) = item else {
                return None;
            };
            let name = module.ident.to_string();
            (!is_test_only(&module.attrs)
                && root.join(&name).join("mod.rs").is_file()
                && !matches!(name.as_str(), "audio_frontend" | "fastconformer"))
            .then_some(name)
        })
        .collect()
}

fn production_family_files(root: &Path) -> BTreeSet<PathBuf> {
    let families = concrete_model_families(root, &parse_source(&root.with_extension("rs")));
    let mut files = BTreeSet::new();
    for family in families {
        let dir = root.join(&family);
        let entry = dir.join("mod.rs");
        let mut visitor = FamilyImports::new(dir, 2, true);
        visitor.visit_file(&parse_source(&entry));
        files.insert(entry);
        files.extend(visitor.files);
    }
    files
}

fn production_family_imports_do_not_gain_private_peers() {
    let root = models_root();
    let models = parse_source(&root.with_extension("rs"));
    let families = concrete_model_families(&root, &models);
    let mut actual = BTreeSet::new();
    for family in &families {
        let dir = root.join(family);
        let mut imports = FamilyImports::new(dir.clone(), 2, true);
        imports.visit_file(&parse_source(&dir.join("mod.rs")));
        let imports = imports.finish();
        assert!(
            !imports.contains("*"),
            "{family} must not glob-import models"
        );
        for target in &families {
            if family != target && imports.contains(target) {
                actual.insert((family.as_str(), target.as_str()));
            }
        }
    }
    assert_eq!(
        actual,
        PRIVATE_FAMILY_EDGES.iter().copied().collect(),
        "move cross-family dependencies to shared helpers"
    );
}

fn production_shared_foundations_do_not_import_model_families() {
    let root = models_root();
    let src = root.parent().unwrap();
    let families = concrete_model_families(&root, &parse_source(&root.with_extension("rs")));
    let lib = parse_source(&src.join("lib.rs"));
    let mut violations = BTreeSet::new();

    // Check the production module trees, including their .rs entry points.
    // Registration/routing and auxiliary-model consumers are not foundations.
    for name in [
        "nn",
        "ggml_runtime",
        "device",
        "audio",
        "capacity",
        "installed_model_store",
        "content_store",
        "capability_pack",
        "model_store_gc",
        "pull",
    ] {
        let module = lib
            .items
            .iter()
            .find_map(|item| match item {
                Item::Mod(module) if module.ident == name && !is_test_only(&module.attrs) => {
                    Some(module)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing production module {name} in lib.rs"));
        let mut imports = FamilyImports::new(src.to_owned(), 0, false);
        imports.visit_item_mod(module);
        let imports = imports.finish();
        if imports.contains("*") {
            violations.insert(format!("{name} -> models::*"));
        }
        for family in imports.intersection(&families) {
            violations.insert(format!("{name} -> models::{family}"));
        }
    }

    assert!(
        violations.is_empty(),
        "shared foundations must not depend on concrete model families:\n{}",
        violations.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn production_import_gate_detects_private_paths_but_not_test_fixtures() {
    let file = syn::parse_file(
        r#"
        use self::peers::sensevoice::Encoder;
        use crate::{models::{self as peers, qwen::Decoder as D}};
        use super::{whisper as w, fastconformer::Encoder};
        #[cfg(test)] use crate::models::fake::Fixture;
        #[cfg(test)] mod fixtures;
        #[cfg(test)] mod tests { use super::super::fake; }
        fn run() {
            #[cfg(test)] { crate::models::fake::run(); }
            peers::cohere::run();
        }
        mod nested { use super::super::mimo_asr; }
    "#,
    )
    .unwrap();
    let mut imports = FamilyImports::new(PathBuf::new(), 2, true);
    imports.visit_file(&file);
    let imports = imports.finish();
    assert_eq!(
        imports,
        [
            "sensevoice",
            "cohere",
            "fastconformer",
            "mimo_asr",
            "qwen",
            "whisper"
        ]
        .map(String::from)
        .into()
    );
}

#[test]
fn foundation_import_gate_distinguishes_families_shared_modules_and_test_code() {
    let file = syn::parse_quote! {
        use crate::models;
        use crate::{models::{self as peers, native_execution_services::ExecutionLaneKey}};
        use super::models::{runtime_receipts::RuntimeReceiptCollector, firered_punc as punc};
        #[cfg(test)] use crate::models::sensevoice as fixture;
        #[cfg(test)] mod fixtures;
        #[cfg(test)] mod tests { use crate::models::sensevoice; }
        #[cfg(all(test, unix))]
        fn fixture() { crate::models::sensevoice::run(); }
        impl Fixtures {
            #[cfg(test)]
            const ENCODER: crate::models::sensevoice::Encoder = fixture();
        }
        #[cfg(any(test, unix))]
        fn live() {
            #[cfg(test)] { peers::sensevoice::run(); }
            peers::qwen::run();
            models::cohere::run();
        }
        mod whisper {}
        mod nested {
            use super::whisper; // A local sibling, not models::whisper.
            use super::super::models::pyannote;
        }
        use crate::models::*;
    };
    let root = models_root();
    let families = concrete_model_families(&root, &parse_source(&root.with_extension("rs")));
    let mut imports = FamilyImports::new(PathBuf::new(), 1, false);
    imports.visit_file(&file);
    let imports = imports.finish();
    assert!(imports.contains("*") && !imports.contains("sensevoice"));
    assert!(imports.contains("native_execution_services") && imports.contains("runtime_receipts"));
    assert_eq!(
        imports
            .intersection(&families)
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["cohere", "firered_punc", "pyannote", "qwen"]
    );
}

fn result_ok_type_name(output: &ReturnType) -> Option<String> {
    let ReturnType::Type(_, output) = output else {
        return None;
    };
    let Type::Path(result) = output.as_ref() else {
        return None;
    };
    let result = result.path.segments.last()?;
    if result.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(arguments) = &result.arguments else {
        return None;
    };
    let GenericArgument::Type(Type::Path(ok_type)) = arguments.args.first()? else {
        return None;
    };
    ok_type
        .path
        .segments
        .last()
        .map(|segment| segment.ident.to_string())
}

fn struct_carries_verified_pack(item: &syn::ItemStruct) -> bool {
    let Fields::Named(fields) = &item.fields else {
        return false;
    };
    fields.named.iter().any(|field| {
        field.ident.as_ref().is_some_and(|name| name == "verified_pack")
            && matches!(
                &field.ty,
                Type::Path(path)
                    if path.path.segments.last().is_some_and(|segment| segment.ident == "VerifiedPack")
            )
    })
}

fn production_model_importers_cannot_call_the_raw_gguf_writer() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        let relative = path.strip_prefix(&root).unwrap_or(&path);
        if matches!(
            relative.to_str(),
            Some("oasr_metadata.rs" | "pack_verifier.rs" | "family_source_gates.rs")
        ) {
            continue;
        }
        let syntax = ProductionSyntax::collect(&path);
        if syntax.calls.contains("write_gguf_file_v0") {
            violations.push(relative.display().to_string());
        }
    }
    assert!(
        violations.is_empty(),
        "production model importers must use OasrPackWriter; raw GGUF calls found in: {}",
        violations.join(", ")
    );
}

fn public_runtime_pack_imports_carry_the_writer_proof() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    let mut checked = 0usize;
    let mut violations = Vec::new();

    for path in files {
        let file = parse_source(&path);
        let structs = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(item) if !is_test_only(&item.attrs) => {
                    Some((item.ident.to_string(), item))
                }
                _ => None,
            })
            .collect::<std::collections::BTreeMap<_, _>>();

        for function in file.items.iter().filter_map(|item| match item {
            Item::Fn(function) if !is_test_only(&function.attrs) => Some(function),
            _ => None,
        }) {
            let name = function.sig.ident.to_string();
            let is_public_pack_import = matches!(function.vis, Visibility::Public(_))
                && name.ends_with("_to_runtime_pack")
                && (name.starts_with("convert_local_") || name.starts_with("import_"));
            if !is_public_pack_import {
                continue;
            }
            checked += 1;
            let Some(ok_type) = result_ok_type_name(&function.sig.output) else {
                violations.push(format!(
                    "{}::{name} must return Result<VerifiedPack or a local result struct, _>",
                    path.strip_prefix(&root).unwrap_or(&path).display()
                ));
                continue;
            };
            if ok_type == "VerifiedPack" {
                continue;
            }
            if !structs
                .get(&ok_type)
                .is_some_and(|result| struct_carries_verified_pack(result))
            {
                violations.push(format!(
                    "{}::{name} returns {ok_type} without a named VerifiedPack field",
                    path.strip_prefix(&root).unwrap_or(&path).display()
                ));
            }
        }
    }

    assert!(
        checked > 0,
        "runtime-pack importer gate matched no functions"
    );
    assert!(
        violations.is_empty(),
        "public runtime-pack importers must return the writer's proof; output paths are diagnostic only:\n{}",
        violations.join("\n")
    );
}

fn production_family_policy_does_not_parse_backend_provider_names() {
    use crate::arch::OpenAsrArchitectureRegistry;

    let root = models_root();
    let src = root.parent().unwrap();
    let mut files = Vec::new();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        rust_files_below(&root.join(descriptor.identity.module_slug), &mut files);
    }
    rust_files_below(&src.join("nn/causal_lm"), &mut files);
    let mut violations = Vec::new();
    for path in files {
        let syntax = ProductionSyntax::collect(&path);
        if syntax.parses_provider_names() {
            violations.push(format!(
                "{} parses {:?}",
                path.strip_prefix(src).unwrap_or(&path).display(),
                syntax.provider_name_parses
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "family policy must consume typed backend kinds/capabilities; raw provider-name parsing belongs in shared runtime code:\n{}",
        violations.join("\n")
    );
}

fn family_policy_is_independent_of_process_and_package_identity() {
    let root = models_root();
    let mut violations = Vec::new();
    for path in production_family_files(&root) {
        let syntax = ProductionSyntax::collect(&path);
        if !syntax.environment_access.is_empty()
            || !syntax.package_digests.is_empty()
            || !syntax.model_id_literals.is_empty()
            || syntax.parses_provider_names()
        {
            violations.push(format!(
                "{}: environment={:?}, digests={:?}, model_ids={:?}, providers={:?}",
                path.strip_prefix(&root).unwrap_or(&path).display(),
                syntax.environment_access,
                syntax.package_digests,
                syntax.model_id_literals,
                syntax.provider_name_parses,
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "family policy depends on process configuration or package identity:\n{}",
        violations.join("\n")
    );
}

#[test]
fn family_policy_rejects_environment_ids_and_digests_but_not_test_code() {
    let mut syntax = ProductionSyntax::default();
    syntax.visit_file(&syn::parse_quote! {
        const BAD_MODEL_ID: &str = "test-identity";
        const BAD_DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        fn bad(model_id: &str, provider_name: &str) {
            let _ = std::env::var("OPENASR_TEST");
            if model_id == "another-model" {}
            let _ = matches!(model_id, "third-model");
            if provider_name == "cuda" {}
        }
        #[cfg(test)] fn fixture() { let _ = std::env::var("allowed-test"); }
    });
    assert_eq!(
        syntax.environment_access,
        BTreeSet::from(["var".into(), "environment function".into()])
    );
    assert_eq!(
        syntax.model_id_literals,
        BTreeSet::from([
            "test-identity".into(),
            "another-model".into(),
            "third-model".into()
        ])
    );
    assert_eq!(syntax.package_digests.len(), 1);
    assert!(syntax.parses_provider_names());
}

fn qwen_shaped_families_quote_only_through_the_bound_decoder_contract() {
    let root = models_root();
    for (relative, required_call) in [
        (
            "funasr_nano/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "mimo_asr/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "firered_llm/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "moss_transcribe_diarize/executor.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
    ] {
        let path = root.join(relative);
        let syntax = ProductionSyntax::collect(&path);
        assert!(
            syntax.calls_or_invokes_method(required_call),
            "{relative} must derive its decoder host quote from {required_call}"
        );
        for retired in [
            "quoted_retained_system_memory_bytes_for_family",
            "qwen_decoder_layer_tensor_descriptors",
            "qwen_decoder_tail_tensor_descriptors",
            "qwen_decoder_runtime_tensor_descriptors",
        ] {
            assert!(
                !syntax.references_identifier(retired),
                "{relative} must not reintroduce split Qwen decoder seam {retired}"
            );
        }
    }
}

fn qwen_shaped_family_constructors_keep_the_bound_plan_tail_compile_chain() {
    let root = models_root();
    let nano = ProductionSyntax::collect(&root.join("funasr_nano/llm_transformer.rs"));
    assert!(
        nano.calls_or_invokes_method("funasr_nano_qwen_decoder_contract")
            && nano.calls_or_invokes_method("from_contract"),
        "FunASR must bind its decoder contract and pass it to the shared audio decoder"
    );
    for (relative, binder) in [
        (
            "../nn/causal_lm/audio_decoder.rs",
            "build_runtime_tensor_reader_from_preflight",
        ),
        (
            "mimo_asr/llm_transformer.rs",
            "mimo_asr_qwen_decoder_contract",
        ),
        (
            "firered_llm/llm_transformer.rs",
            "firered_llm_qwen_decoder_contract",
        ),
    ] {
        let syntax = ProductionSyntax::collect(&root.join(relative));
        for required in [
            binder,
            "for_qwen_family",
            "load_qwen_decoder_tail_from_contract",
        ] {
            assert!(
                syntax.calls_or_invokes_method(required),
                "{relative} must keep its production decoder on the bound contract chain; missing {required}"
            );
        }
        assert!(
            syntax.calls_or_invokes_method("compile_qwen_whole_decoder_graph_from_prepared_plan")
                || syntax.calls_or_invokes_method(
                    "compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa"
                ),
            "{relative} must materialize the prepared decoder through a shared compile seam"
        );
    }

    let moss_prepare = "moss_transcribe_diarize/executor.rs";
    let syntax = ProductionSyntax::collect(&root.join(moss_prepare));
    for required in [
        "moss_td_qwen_decoder_contract",
        "for_qwen_family",
        "load_qwen_decoder_tail_from_contract",
    ] {
        assert!(
            syntax.calls_or_invokes_method(required),
            "{moss_prepare} must keep its production decoder on the bound contract chain; missing {required}"
        );
    }
    let moss_compile = "moss_transcribe_diarize/llm_decoder.rs";
    let moss_compile_syntax = ProductionSyntax::collect(&root.join(moss_compile));
    assert!(
        moss_compile_syntax
            .calls_or_invokes_method("compile_qwen_whole_decoder_graph_from_prepared_plan")
            || moss_compile_syntax.calls_or_invokes_method(
                "compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa"
            ),
        "{moss_compile} must materialize the prepared decoder through the shared compile seam"
    );
    assert!(
        syntax.calls_or_invokes_method("quoted_qwen_decoder_system_memory_bytes")
            && moss_compile_syntax.references_identifier("QwenWholeDecoderPlan"),
        "MOSS must admit the decoder through the shared Qwen contract and compile its prepared plan"
    );
}

// Detect explicit request-shaped components without prescribing the other
// fields, their order, or the number of components in a resident key.
fn request_key_components(ty: &syn::Type) -> BTreeSet<String> {
    #[derive(Default)]
    struct RequestComponents(BTreeSet<String>);

    impl<'ast> Visit<'ast> for RequestComponents {
        fn visit_ident(&mut self, ident: &'ast syn::Ident) {
            let name = ident.to_string();
            let normalized = name.replace('_', "").to_ascii_lowercase();
            if [
                "requestcapacity",
                "decodecapacity",
                "decodercapacity",
                "kvcachecapacity",
                "kvcapacity",
                "seq2seqresidentcapacity",
                "positions",
                "positioncount",
                "maxcontext",
                "contextlength",
                "contextlen",
                "maxseq",
                "maxgeneratedtokens",
                "maxtokens",
                "tokenbudget",
                "promptlength",
                "promptlen",
                "requestshape",
                "decodebudget",
            ]
            .iter()
            .any(|term| normalized.contains(term))
            {
                self.0.insert(name);
            }
        }
    }

    let mut components = RequestComponents::default();
    components.visit_type(ty);
    components.0
}

#[test]
fn resident_key_check_ignores_legal_components_and_visits_nested_request_types() {
    let legal = syn::parse_quote!((PackContentKey, Option<BackendIdentity>, OutputPlan,));
    assert!(request_key_components(&legal).is_empty());
    let illegal = syn::parse_quote!((PackContentKey, Option<RequestCapacity>, [u8; MAX_POSITIONS]));
    assert_eq!(
        request_key_components(&illegal),
        BTreeSet::from(["MAX_POSITIONS".into(), "RequestCapacity".into()])
    );
}

fn resident_model_actor_keys_exclude_request_capacity() {
    let root = models_root();
    for (relative, alias) in [
        ("model_executor.rs", "StagesKey"),
        (
            "granite_speech/executor.rs",
            "GraniteSpeechPreparedRuntimeCacheKey",
        ),
    ] {
        let source = parse_source(&root.join(relative));
        let key = source
            .items
            .iter()
            .find_map(|item| match item {
                syn::Item::Type(item) if item.ident == alias => Some(&item.ty),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing resident key alias {alias} in {relative}"));
        let forbidden = request_key_components(key);
        assert!(
            forbidden.is_empty(),
            "{relative}::{alias} contains request-shaped components: {forbidden:?}"
        );
    }
}

fn families_without_output_plan_keys_keep_plan_invariant_topology() {
    let root = models_root();
    // Whisper uses the shared stage owner instead of a private decoder pool.
    let whisper = ProductionSyntax::collect(&root.join("whisper/ggml_executor.rs"));
    assert!(whisper.references_identifier("ModelExecutor"));
    for private_owner in ["SessionPool", "SealedCpuSession"] {
        assert!(!whisper.references_identifier(private_owner));
    }

    let forbidden = [
        "GgmlDecodeOutputPlan",
        "DeviceGreedyStepOutputMode",
        "NativeFirstMaxToken",
        "DeviceTop1",
    ];
    for relative in [
        "whisper/ggml_executor.rs",
        "whisper/ggml_decoder_graph.rs",
        "dolphin/executor.rs",
        "parakeet_tdt/executor.rs",
        "nemotron_streaming/executor.rs",
    ] {
        let syntax = ProductionSyntax::collect(&root.join(relative));
        for ident in forbidden {
            assert!(
                !syntax.references_identifier(ident),
                "{relative} topology is plan-invariant and must not reference {ident}"
            );
        }
    }
}

fn sensevoice_production_uses_complete_frame_logits() {
    let root = models_root().join("sensevoice");
    let encoder = std::fs::read_to_string(root.join("encoder_graph.rs"))
        .expect("read SenseVoice encoder graph");
    assert!(
        encoder.contains("compute_output_f32_rows_with_evidence(logits, vocab_size, frames)"),
        "SenseVoice production must read back complete frame logits",
    );
    for forbidden in ["FrameTokenIds", "top1_argmax_first_max", "device_greedy"] {
        assert!(
            !encoder.contains(forbidden),
            "SenseVoice encoder must not authorize compact output through '{forbidden}'",
        );
    }

    let executor =
        std::fs::read_to_string(root.join("executor.rs")).expect("read SenseVoice executor");
    for forbidden in [
        "FrameTokenIds",
        "encode_lfr_with_prompt_frame_token_ids",
        "device_greedy_step_output_mode",
        "DeviceGreedyStepOutputMode",
    ] {
        assert!(
            !executor.contains(forbidden),
            "SenseVoice executor must not restore compact output path '{forbidden}'",
        );
    }
}

fn granite_token_embeddings_stay_mapped_and_family_local() {
    let root = models_root();
    let granite_root = root.join("granite_speech");
    assert!(
        !granite_root.join("runtime_provider.rs").exists(),
        "Granite must not restore the shallow host-f32 runtime provider",
    );

    let executor =
        std::fs::read_to_string(granite_root.join("executor.rs")).expect("read Granite executor");
    assert!(
        executor.contains("load_mapped_token_embedding_table_from_reader")
            && executor.contains("MappedTokenEmbeddingTable"),
        "Granite production must own the shared mmap-backed token-row gatherer",
    );
    assert!(
        executor.contains("device_greedy_step_output_mode_for_resolved_runtime"),
        "Granite must consume the shared planner instead of a provider compact allowlist",
    );
    assert!(
        !executor.contains("device_greedy_step_output_mode("),
        "Granite must not restore the pre-planner Cuda/Vulkan compact shim",
    );
    for forbidden in [
        "GraniteSpeechDecoderWeightProvider",
        "load_tensors_from_preflight",
        "host_tensor_f32_copy_dequantized_by_name",
    ] {
        assert!(
            !executor.contains(forbidden),
            "Granite executor must not restore shallow/full-f32 seam '{forbidden}'",
        );
    }

    let decode_executor = std::fs::read_to_string(granite_root.join("decode_executor.rs"))
        .expect("read Granite decode executor");
    assert!(
        decode_executor.contains("decode_step_from_embedding")
            && decode_executor.contains("gather_rows(&[new_token])"),
        "Granite incremental decode must materialize exactly one mapped token row per step",
    );
}

fn file_transcription_uses_explicit_inventory_policies() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // Scope this to file dispatch, not native.rs's content-bound Granite
    // compatibility shim or streaming session setup.
    let dispatch = ProductionSyntax::collect(&root.join("api/backend/native_transcribe.rs"));
    let overrides = dispatch.file_architecture_overrides();
    assert!(
        overrides.is_empty(),
        "file ASR policy must come from the descriptor: {overrides:?}"
    );
    let modules = root.join("api/backend/native_transcribe");
    let mut files = Vec::new();
    rust_files_below(&modules, &mut files);
    for path in files
        .into_iter()
        .filter(|path| path.parent() == Some(modules.as_path()) && !path.ends_with("tests.rs"))
    {
        let syntax = ProductionSyntax::collect(&path);
        assert!(
            syntax.file_architecture_overrides().is_empty(),
            "{}: family policy override {:?}",
            path.display(),
            syntax.file_architecture_overrides()
        );
        assert!(
            !syntax.calls_or_invokes_method("embedder_pack_installed"),
            "{}: must honor selected embedder",
            path.display()
        );
    }
    let inventory = ProductionSyntax::collect(&root.join("arch/mod.rs"));
    assert!(
        inventory.descriptor_updates.is_empty(),
        "declare family policy fields explicitly: {:?}",
        inventory.descriptor_updates
    );
}

#[test]
fn file_policy_gate_distinguishes_production_dispatch_from_fixtures() {
    let mut syntax = ProductionSyntax::default();
    syntax.visit_file(&syn::parse_quote! {
        fn dispatch(model_architecture: &str, provider_name: &str) {
            if model_architecture == crate::arch::COHERE_V2_GGML_ARCHITECTURE_ID {}
            if "whisper" != family.model_architecture {}
            match model_architecture { "a" | "b" => true, "c" => false, _ => false };
            if provider_name == "CUDA" {}
            let _ = OpenAsrExecutionContract { phrase_bias: strategy, ..base.execution_contract };
        }
    });
    assert_eq!(
        syntax.file_architecture_overrides(),
        BTreeSet::from(["COHERE_V2_GGML_ARCHITECTURE_ID", "whisper", "a", "b", "c"])
    );
    assert!(syntax.parses_provider_names());
    assert!(
        syntax
            .descriptor_updates
            .contains("OpenAsrExecutionContract")
    );

    let mut clean = ProductionSyntax::default();
    clean.visit_file(&syn::parse_quote! {
        #[cfg(test)]
        const FAMILY: &str = WHISPER_GGML_ARCHITECTURE_ID;
        #[cfg(test)]
        static ROW: OpenAsrArchitectureDescriptor = OpenAsrArchitectureDescriptor { ..base };
        fn dispatch() {
            resolve_auxiliary_execution_plan(services, crate::models::qwen::QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID, intent);
            if family.model_architecture == selected.model_architecture {}
            if lane.provider() == ExecutionProvider::Cuda {}
            let _ = LongFormOptions { mode, ..defaults };
        }
        #[cfg(test)]
        mod tests {
            fn fixture() {
                if model_architecture == WHISPER_GGML_ARCHITECTURE_ID {}
                if backend_name == "cuda" {}
                let _ = OpenAsrArchitectureDescriptor { ..base };
            }
        }
    });
    assert!(clean.file_architecture_overrides().is_empty());
    assert!(!clean.parses_provider_names());
    assert!(clean.descriptor_updates.is_empty());
}

fn shared_decode_topologies_call_their_declared_driver() {
    use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrDecodeDriverStrategy};

    let root = models_root();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        let (required_call, requires_truncation_forwarding) =
            match descriptor.topology_contract.decode_driver {
                OpenAsrDecodeDriverStrategy::SharedSeq2SeqGreedy { .. } => {
                    ("run_builtin_seq2seq_decode_policy", true)
                }
                OpenAsrDecodeDriverStrategy::SharedCtcGreedy { .. } => {
                    ("run_builtin_ctc_decode_policy", false)
                }
                OpenAsrDecodeDriverStrategy::Dedicated { .. } => continue,
            };

        let family_root = root.join(descriptor.identity.module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        let mut calls = BTreeSet::new();
        let mut methods = BTreeSet::new();
        for path in files {
            let syntax = ProductionSyntax::collect(&path);
            calls.extend(syntax.calls);
            methods.extend(syntax.methods);
        }

        assert!(
            calls.contains(required_call),
            "inventory family '{}' declares {:?} but its production AST never calls {required_call}",
            descriptor.identity.model_family,
            descriptor.topology_contract.decode_driver,
        );
        if requires_truncation_forwarding {
            assert!(
                methods.contains("into_decode_truncation"),
                "inventory family '{}' uses the shared seq2seq driver but never forwards its stop reason",
                descriptor.identity.model_family,
            );
        }
    }
}

fn decode_drivers_forward_request_scoped_work_progress() {
    use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrDecodeDriverStrategy};

    let root = models_root();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        if matches!(
            descriptor.topology_contract.decode_driver,
            OpenAsrDecodeDriverStrategy::Dedicated { .. }
        ) {
            continue;
        }

        let family_root = root.join(descriptor.identity.module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        assert!(
            files.iter().any(|path| {
                ProductionSyntax::collect(path)
                    .calls_or_invokes_method("decode_work_progress_observer")
            }),
            "inventory family '{}' must forward the request-scoped decode work observer into its shared driver",
            descriptor.identity.model_family,
        );
    }

    for module_slug in [
        "dolphin",
        "nemotron_streaming",
        "parakeet_tdt",
        "xasr_zipformer",
    ] {
        let family_root = root.join(module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        assert!(
            files.iter().any(|path| {
                ProductionSyntax::collect(path)
                    .calls_or_invokes_method("decode_work_progress_observer")
            }),
            "dedicated decode family '{module_slug}' must forward the request-scoped decode work observer into its natural work loop",
        );
    }

    let seq2seq_source = std::fs::read_to_string(root.join("seq2seq_greedy_decode.rs"))
        .expect("read shared seq2seq driver");
    assert!(
        !seq2seq_source.contains("thread_local!") && !seq2seq_source.contains("TokenStepProgress"),
        "shared decode progress must travel with the request, never caller-thread TLS",
    );
}

#[test]
fn evidence_gate_checks_each_generic_step_impl_and_excludes_test_fixtures() {
    let file: syn::File = syn::parse_quote! {
        impl<M> crate::Seq2SeqGreedyDecodeStepExecutor for First<M> {
            fn take_compute_evidence(&mut self) {}
        }
        impl Seq2SeqGreedyDecodeStepExecutor for Second {
            #[cfg(test)]
            fn take_compute_evidence(&mut self) {}
        }
        #[cfg(test)]
        mod fixtures {
            impl Seq2SeqGreedyDecodeStepExecutor for TestOnly {}
        }
    };
    let mut syntax = ProductionSyntax::default();
    syntax.visit_file(&file);
    assert_eq!(syntax.seq2seq_step_evidence, [true, false]);
}

fn production_seq2seq_step_executors_mint_compute_evidence() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    for path in files {
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        if !source.contains("Seq2SeqGreedyDecodeStepExecutor") {
            continue;
        }
        let evidence = ProductionSyntax::collect(&path).seq2seq_step_evidence;
        if evidence.is_empty() {
            continue;
        }
        assert!(
            evidence.into_iter().all(|minted| minted),
            "{} implements Seq2SeqGreedyDecodeStepExecutor without take_compute_evidence; GPU receipts fail closed without a minted selection witness",
            path.display()
        );
        for (line_no, line) in source.lines().enumerate() {
            if line.contains("compute_outputs_into_f32(")
                && !line.contains("compute_outputs_into_f32_with_evidence")
            {
                panic!(
                    "{}:{} discards compute evidence via compute_outputs_into_f32; seq2seq token steps must use compute_outputs_into_f32_with_evidence or compute_greedy_step_output_with_evidence",
                    path.display(),
                    line_no + 1
                );
            }
        }
    }
    let granite_session = root.join("granite_speech/decode_session.rs");
    let granite_source = std::fs::read_to_string(&granite_session)
        .unwrap_or_else(|error| panic!("read {}: {error}", granite_session.display()));
    assert!(
        granite_source.contains("compute_outputs_into_f32_with_evidence")
            && granite_source.contains("compute_greedy_step_output_with_evidence"),
        "granite growing-KV and reuse decode paths must both mint a compute witness"
    );
    for (line_no, line) in granite_source.lines().enumerate() {
        if line.contains("compute_outputs_into_f32(")
            && !line.contains("compute_outputs_into_f32_with_evidence")
        {
            panic!(
                "{}:{} growing-KV logits readback drops compute evidence",
                granite_session.display(),
                line_no + 1
            );
        }
    }
}

fn auxiliary_progress_is_explicit_and_request_scoped() {
    let source_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/diarize");
    for relative in ["segment/mod.rs", "external.rs", "voice_id/identity.rs"] {
        let path = source_root.join(relative);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert!(
            source.contains("WorkProgressObserver"),
            "{} must carry the shared request-local work observer explicitly",
            path.display(),
        );
        for forbidden in [
            "thread_local!",
            "ProgressGuard",
            "install_window_progress_sink",
            "install_embedding_progress_sink",
            "install_identity_batch_progress_sink",
        ] {
            assert!(
                !source.contains(forbidden),
                "{} must not restore auxiliary progress side channel '{forbidden}'",
                path.display(),
            );
        }
    }
}

#[test]
fn production_source_boundaries() {
    production_family_imports_do_not_gain_private_peers();
    production_shared_foundations_do_not_import_model_families();
    production_model_importers_cannot_call_the_raw_gguf_writer();
    public_runtime_pack_imports_carry_the_writer_proof();
    production_family_policy_does_not_parse_backend_provider_names();
    family_policy_is_independent_of_process_and_package_identity();
    qwen_shaped_families_quote_only_through_the_bound_decoder_contract();
    qwen_shaped_family_constructors_keep_the_bound_plan_tail_compile_chain();
    resident_model_actor_keys_exclude_request_capacity();
    families_without_output_plan_keys_keep_plan_invariant_topology();
    sensevoice_production_uses_complete_frame_logits();
    granite_token_embeddings_stay_mapped_and_family_local();
    file_transcription_uses_explicit_inventory_policies();
    shared_decode_topologies_call_their_declared_driver();
    decode_drivers_forward_request_scoped_work_progress();
    production_seq2seq_step_executors_mint_compute_evidence();
    auxiliary_progress_is_explicit_and_request_scoped();
    resident_runtime_audit::check_source_ownership();
    source_preflight_audit::production_runtime_construction_cannot_bypass_gguf_preflight();
}

mod resident_runtime_audit {
    //! Model-agnostic integration gates for runtime-cost invariants that used
    //! to be enforced only by prose in `docs/MODEL_ONBOARDING.md` plus a human's
    //! eyes on the published model card -- which is exactly how families slipped
    //! through rebuilding their whole runtime per request (mimo-asr) or (in earlier
    //! incidents) dequantizing weights to host f32.
    //!
    //! These are **source-tree audits** (tests only; nothing here ships in a
    //! release binary), the same lever `family_integration_audit`'s test-only
    //! checks use to lock an SSOT list against the on-disk tree. They read the
    //! repository source under `CARGO_MANIFEST_DIR`, so they run in CI with no
    //! model packs and no inference, and they fail closed the moment a NEW family's
    //! source is added without meeting the invariant -- catching the next family at
    //! integration time instead of after publishing.
    //!
    //! - **K1 (keep quantized):** [`k1_host_f32_loader_sites_match_inventory`] locks
    //!   the set of source files that materialize a tensor to a host `Vec<f32>`
    //!   (via the reader's `host_tensor_f32_copy*` helpers) against the committed
    //!   inventory `crates/openasr-core/tests/fixtures/host_f32_loader_sites.txt`. A new host-f32
    //!   loader site turns CI red until it is added to the inventory -- which is the
    //!   point of human review: the reviewer certifies it loads only tensors that
    //!   legitimately stay f32/f16 (norms, biases, conv kernels, get_rows
    //!   embeddings, positional tables), NOT a rank-2 `mul_mat` weight, which must
    //!   bind natively (`weight_tensor_payload_by_name` + `new_matmul_weight_2d_typed`;
    //!   see `dolphin::executor::insert_pool_tensor` classifying per tensor). This
    //!   is the structural complement to the pack-header quant floor
    //!   (`pack_quant_audit`) and the model card's RAM-ordering self-check.
    //!
    //! - **K2 (resident reuse):** [`k2_every_ggml_executor_family_is_registered`]
    //!   and [`k2_registered_families_reference_a_resident_cache`] derive the
    //!   expected family set from required architecture facets. Prepared-runtime
    //!   ownership and reuse are universal execution-module invariants, not
    //!   family-selectable claims. A dedicated ggml-executor directory
    //!   (`models/<module_slug>/executor.rs` or `ggml_executor.rs`) must have a
    //!   descriptor row; there is no hand-maintained classification table or
    //!   exemption path. Every derived family must reference a resident
    //!   runtime-cache primitive in its own module (so a per-request `Runtime::new()`
    //!   rebuild has somewhere to be cached). The byte-identity of a cache HIT vs a
    //!   fresh build is proved per family by that family's own dev-pack e2e test,
    //!   which this static gate backstops.
    //!
    //! - **K3 (physical-lane identity):**
    //!   [`k3_registered_families_reference_physical_execution_lane_identity`]
    //!   requires every inventory-derived resident family to derive native-owner keys through
    //!   `ExecutionLaneKey`, not the historical coarse CPU-vs-GPU enum. The lane
    //!   identity includes provider, physical device, placement and graph backend,
    //!   so a runtime built on one card/candidate cannot be handed to another.
    //!
    //! - **K4 (owner-bound lifetime):** process-resident state must use an admitted
    //!   host owner, prepared-runtime owner, or dedicated pinned actor. Family-local
    //!   `unsafe impl Send` wrappers and retired thread-affine checkout shapes are
    //!   forbidden.
    //!
    //! - **Resident footprint:** [`resident_footprint_inventory_is_complete`] locks every
    //!   live descriptor to a validated, backend-neutral topology with both binding
    //!   alternatives, explicit split/unified variants, and bounded checkout/session
    //!   limits. Construction/publication contracts are tested below.

    #![cfg(test)]

    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use super::{ProductionSyntax, rust_files_below as collect_rs_files};
    use crate::arch::OpenAsrArchitectureRegistry;
    use crate::arch::runtime_footprint::ResidentRepresentation;

    /// The committed K1 inventory (see the file's own header for the contract).
    const HOST_F32_LOADER_SITES_INVENTORY: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/host_f32_loader_sites.txt"
    ));

    /// Reader helpers that materialize a tensor into a host `Vec<f32>`. Any source
    /// file calling one of these is a "host-f32 loader site" for K1.
    const HOST_F32_LOADER_CALLS: &[&str] = &[
        "host_tensor_f32_copy_dequantized_by_name",
        "host_tensor_f32_copy_by_name",
        "host_tensor_f32_copy_by_id",
    ];

    /// Pooled file execution relies on the exclusive same-key wait and rollback
    /// behavior of this session pool. A prepared-data cache alone cannot provide it.
    const OFFLINE_SESSION_POOL: &str = "SessionPool";

    /// Construction/publication surfaces are explicit so adding a new owner path
    /// requires an inventory row and a reviewable symbol, rather than merely adding a
    /// word to a denylist.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum ResidentSurface {
        Models,
        GgmlRuntime,
        Auxiliary,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ResidentSiteStatus {
        Active,
    }

    const RESIDENT_CONSTRUCTION_PUBLICATION_INVENTORY: &[(
        ResidentSurface,
        &str,
        &str,
        ResidentSiteStatus,
    )] = &[
        (
            ResidentSurface::Models,
            "models/admitted_host_object_cache.rs",
            "AdmittedHostObjectCache",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Models,
            "models/native_execution_services/session.rs",
            "SessionPool",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Models,
            "models/native_execution_services/session.rs",
            "SharedSessionPool",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Models,
            "models/native_execution_services/session.rs",
            "SessionCheckout",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Models,
            "models/native_execution_services/session.rs",
            "SealedModelCache",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Models,
            "models/prepared_runtime_cache.rs",
            "PreparedRuntimeCache",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/backend_memory.rs",
            "BackendMemoryAbi",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/backend_memory_admission.rs",
            "NativeMemoryAllocationTransaction",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/cpu_graph/weights.rs",
            "GgmlLoadedWeightContext",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/cpu_graph/weights.rs",
            "LoadedWeightOwnerCache",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/cpu_graph/weights.rs",
            "LOADED_WEIGHT_OWNER_SLOTS",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/cpu_graph/backend.rs",
            "THREAD_BACKEND_CACHE_BY_KIND",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::GgmlRuntime,
            "ggml_runtime/cpu_graph/runner.rs",
            "GgmlCpuStepBufferPool",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "models/policy_resolved_aux_runtime.rs",
            "AuxiliaryRuntimeOwnerCache",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "models/policy_resolved_aux_runtime.rs",
            "AuxiliaryPinnedRuntimeCacheKey",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "models/policy_resolved_aux_runtime.rs",
            "AuxiliaryRuntimeCacheKey",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "diarize/embed/policy_family.rs",
            "AuxiliaryRuntimeCacheKey",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "diarize/nemotron/policy.rs",
            "SessionWorker",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "diarize/segment/policy_runtime.rs",
            "AuxiliaryRuntimeCacheKey",
            ResidentSiteStatus::Active,
        ),
        (
            ResidentSurface::Auxiliary,
            "diarize/vad/firered_stream/realtime_runtime.rs",
            "SessionCheckout",
            ResidentSiteStatus::Active,
        ),
    ];

    /// Owner-layer lease construction seams. Broker `try_reserve_batch` is not
    /// listed: families must enter through these functions so receipts attach.
    const LEASE_CONSTRUCTION_METHODS: &[&str] = &[
        "try_allocate",
        "try_allocate_transaction",
        "try_reserve_invocation",
        "attach_receipt",
    ];

    const LEASE_CONSTRUCTION_INVENTORY: &[(&str, &str)] = &[
        ("diarize/embed/policy_family.rs", "try_allocate"),
        ("diarize/external.rs", "try_reserve_invocation"),
        ("diarize/nemotron/mod.rs", "try_reserve_invocation"),
        ("diarize/nemotron/policy.rs", "try_reserve_invocation"),
        ("diarize/nemotron/policy.rs", "try_allocate_transaction"),
        ("diarize/nemotron/streaming.rs", "try_reserve_invocation"),
        (
            "diarize/segment/diarizen/runtime.rs",
            "try_allocate_transaction",
        ),
        (
            "diarize/segment/policy_runtime.rs",
            "try_allocate_transaction",
        ),
        (
            "diarize/vad/firered_stream/realtime_runtime.rs",
            "try_allocate_transaction",
        ),
        ("diarize/vad/firered_stream/mod.rs", "try_allocate"),
        ("diarize/vad/firered_stream/streaming.rs", "try_allocate"),
        ("ggml_runtime/backend_memory_admission.rs", "attach_receipt"),
        ("ggml_runtime/cpu_graph/memory.rs", "try_reserve_invocation"),
        ("device/execution_memory.rs", "attach_receipt"),
        ("device/pack_weight_residency.rs", "attach_receipt"),
        ("models/native_execution_services.rs", "attach_receipt"),
        (
            "models/native_execution_services/session.rs",
            "try_allocate_transaction",
        ),
        ("models/firered_punc/runtime.rs", "try_allocate_transaction"),
        ("models/granite_speech/decode_session.rs", "try_allocate"),
        (
            "models/prepared_runtime_cache.rs",
            "try_allocate_transaction",
        ),
        (
            "models/qwen/forced_aligner_runtime.rs",
            "try_allocate_transaction",
        ),
        ("models/system_memory_owner.rs", "try_allocate"),
        ("models/system_memory_owner.rs", "try_allocate_transaction"),
    ];

    /// The dedicated-executor file names that mark a `models/<family>/` directory
    /// as a ggml-executor family.
    const GGML_EXECUTOR_FILE_NAMES: &[&str] = &["executor.rs", "ggml_executor.rs"];

    fn models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/models")
    }

    /// Recursively collects every `.rs` file under `dir`.
    fn parse_inventory(inventory: &str) -> BTreeSet<String> {
        inventory
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_string)
            .collect()
    }

    /// Keep the loader and owner gates aligned when frontends or decoders move
    /// out of a family. Existing model inventory entries are relative to models/.
    fn model_and_shared_sources() -> impl Iterator<Item = (String, PathBuf)> {
        let models = models_dir();
        let src = models.parent().unwrap().to_path_buf();
        let mut files = Vec::new();
        collect_rs_files(&models, &mut files);
        collect_rs_files(&src.join("audio"), &mut files);
        collect_rs_files(&src.join("nn/causal_lm"), &mut files);
        files.into_iter().map(move |file| {
            let root = if file.starts_with(&models) {
                &models
            } else {
                &src
            };
            (source_relative(root, &file), file)
        })
    }

    fn source_relative(src_root: &Path, file: &Path) -> String {
        file.strip_prefix(src_root)
            .expect("file under src root")
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/")
    }

    fn resident_symbol_class(symbol: &str) -> Option<&'static str> {
        let lower = symbol.to_ascii_lowercase();
        if lower.starts_with("test") || lower.contains("profile") {
            return None;
        }
        if matches!(
            symbol,
            "BackendMemoryAbi"
                | "GgmlLoadedWeightContext"
                | "LoadedWeightOwnerCache"
                | "GgmlCpuStepBufferPool"
                | "LOADED_WEIGHT_OWNER_SLOTS"
                | "THREAD_BACKEND_CACHE_BY_KIND"
        ) {
            return Some(match symbol {
                "BackendMemoryAbi" => "backend-memory",
                "GgmlLoadedWeightContext" => "loaded-weight-context",
                "LoadedWeightOwnerCache" => "resident-owner",
                "GgmlCpuStepBufferPool" => "step-buffer-pool",
                "LOADED_WEIGHT_OWNER_SLOTS" | "THREAD_BACKEND_CACHE_BY_KIND" => "tls-cache",
                _ => unreachable!(),
            });
        }
        if lower.contains("residentcache") {
            Some("resident-cache")
        } else if lower.contains("runtimecache")
            && !lower.contains("cachekey")
            && !lower.contains("error")
        {
            Some("runtime-cache")
        } else if matches!(
            symbol,
            "SessionPool" | "SharedSessionPool" | "SessionCheckout" | "SealedModelCache"
        ) {
            Some("resident-owner")
        } else if lower.ends_with("runtimepool")
            || lower.ends_with("runtimeownerpool")
            || lower.ends_with("actorpool")
        {
            Some("actor-pool")
        } else if lower.ends_with("actorcheckout") {
            Some("actor-checkout")
        } else if lower == "admittedhostobjectcache"
            || lower == "builtinpreparedruntimecache"
            || lower == "preparedruntimecache"
            || lower == "auxiliaryruntimeownercache"
            || lower == "auxiliarypinnedruntimecachekey"
            || lower == "auxiliaryruntimecachekey"
            || lower == "residentcheckoutpool"
            || lower == "nativememoryallocationtransaction"
        {
            Some("resident-owner")
        } else {
            None
        }
    }

    fn resident_inventory_set() -> BTreeSet<(String, String, String)> {
        let mut inventory: BTreeSet<_> = RESIDENT_CONSTRUCTION_PUBLICATION_INVENTORY
            .iter()
            .filter(|(_, path, symbol, _)| {
                !matches!(
                    (*path, *symbol),
                    ("diarize/embed/policy_family.rs", "AuxiliaryRuntimeCacheKey")
                        | (
                            "diarize/segment/policy_runtime.rs",
                            "AuxiliaryRuntimeCacheKey"
                        )
                        | (
                            "diarize/vad/firered_stream/realtime_runtime.rs",
                            "SessionCheckout"
                        )
                )
            })
            .filter_map(|(_, path, symbol, _)| {
                resident_symbol_class(symbol).map(|class| {
                    (
                        (*path).to_string(),
                        (*symbol).to_string(),
                        class.to_string(),
                    )
                })
            })
            .collect();
        inventory.insert((
            "models/cohere_v2/weight_owner.rs".to_string(),
            "CohereV2WeightOwnerActorPool".to_string(),
            "actor-pool".to_string(),
        ));
        inventory
    }

    fn declared_symbols(source: &str) -> impl Iterator<Item = String> + '_ {
        source.lines().filter_map(|line| {
            let mut line = line.trim();
            for prefix in ["pub(crate) ", "pub(super) ", "pub ", "unsafe "] {
                line = line.strip_prefix(prefix).unwrap_or(line);
            }
            for keyword in ["struct ", "enum ", "type ", "static ", "const ", "impl "] {
                let Some(rest) = line.strip_prefix(keyword) else {
                    continue;
                };
                let symbol: String = rest
                    .chars()
                    .take_while(|character| character.is_ascii_alphanumeric() || *character == '_')
                    .collect();
                if !symbol.is_empty() {
                    return Some(symbol);
                }
            }
            None
        })
    }

    /// Inventory-independent machine discovery. It scans declarations and TLS/static
    /// publication shapes across the supplied Rust source tree, classifies only
    /// resident-shaped symbols, and returns `(path, symbol, class)` identities.
    fn discover_resident_construction_inventory(
        src_root: &Path,
    ) -> BTreeSet<(String, String, String)> {
        let mut files = Vec::new();
        collect_rs_files(src_root, &mut files);
        let mut discovered = BTreeSet::new();
        for file in files {
            let relative = source_relative(src_root, &file);
            let source = std::fs::read_to_string(&file)
                .unwrap_or_else(|error| panic!("read resident source {}: {error}", file.display()));
            for symbol in declared_symbols(&source) {
                let Some(class) = resident_symbol_class(&symbol) else {
                    continue;
                };
                discovered.insert((relative.clone(), symbol, class.to_string()));
            }
        }
        discovered
    }

    /// K1: the on-disk set of host-f32 loader sites must equal the committed
    /// inventory. A new file that materializes a tensor to host f32 (the load-time
    /// dequant pitfall for a bulk weight) turns this red until reviewed and added.
    fn k1_host_f32_loader_sites_match_inventory() {
        let mut on_disk = BTreeSet::new();
        for (relative, file) in model_and_shared_sources() {
            // This audit module names the loader helpers in string constants; it is
            // not itself a loader site.
            if relative == "family_source_gates.rs" {
                continue;
            }
            let syntax = ProductionSyntax::collect(&file);
            if HOST_F32_LOADER_CALLS
                .iter()
                .any(|call| syntax.calls_or_invokes_method(call))
            {
                on_disk.insert(relative);
            }
        }

        let inventory = parse_inventory(HOST_F32_LOADER_SITES_INVENTORY);

        let unlisted: Vec<_> = on_disk.difference(&inventory).cloned().collect();
        let stale: Vec<_> = inventory.difference(&on_disk).cloned().collect();

        assert!(
            unlisted.is_empty(),
            "K1 keep-quantized gate: these source files materialize a tensor to host \
         f32 but are NOT in crates/openasr-core/tests/fixtures/host_f32_loader_sites.txt. Add each \
         after certifying it loads only sanctioned f32/f16 tensors (norms, biases, \
         conv kernels, get_rows embeddings, positional tables) -- NEVER a rank-2 \
         mul_mat weight (bind those natively; see MODEL_ONBOARDING.md): {unlisted:?}"
        );
        assert!(
            stale.is_empty(),
            "K1 keep-quantized gate: these inventory entries no longer call a host-f32 \
         loader; remove the stale lines from crates/openasr-core/tests/fixtures/host_f32_loader_sites.txt: \
         {stale:?}"
        );
    }

    /// Discovers the `models/<family>/` directories that carry a dedicated ggml
    /// executor file.
    fn on_disk_ggml_executor_families(models_dir: &Path) -> BTreeSet<String> {
        let mut files = Vec::new();
        collect_rs_files(models_dir, &mut files);
        files
            .into_iter()
            .filter_map(|path| {
                let relative = path.strip_prefix(models_dir).ok()?;
                let mut parts = relative.components();
                let family = parts.next()?.as_os_str().to_str()?;
                let file = parts.next()?.as_os_str().to_str()?;
                (parts.next().is_none() && GGML_EXECUTOR_FILE_NAMES.contains(&file))
                    .then(|| family.to_owned())
            })
            .collect()
    }

    /// Derives the resident-executor family set from the canonical architecture
    /// inventory. The physical Rust directory is an explicit identity facet
    /// (`module_slug`); the conformance profile remains the public/audit name.
    /// Ownership, content-id eviction and graph reuse are supplied by the shared
    /// execution module and therefore are not repeated as self-certified family
    /// fields.
    fn registered_ggml_executor_families() -> BTreeSet<String> {
        let registry = OpenAsrArchitectureRegistry::with_builtins();
        registry.validate_references().unwrap_or_else(|error| {
            panic!("canonical architecture inventory is invalid: {error:?}")
        });
        registry
            .descriptors()
            .iter()
            .map(|descriptor| descriptor.identity.module_slug.to_string())
            .collect()
    }

    #[test]
    fn resident_footprint_inventory_is_complete() {
        let registry = OpenAsrArchitectureRegistry::with_builtins();
        let descriptors = registry.descriptors();
        assert!(
            !descriptors.is_empty(),
            "architecture registry must not be empty"
        );

        registry
            .validate_references()
            .expect("valid architecture registry");
        for descriptor in descriptors {
            for component in descriptor.resident_footprint.components() {
                assert!(
                    component
                        .representations()
                        .contains(&ResidentRepresentation::HostImportedBinding),
                    "{} component {} must declare host-import representation alternative",
                    descriptor.identity.model_architecture,
                    component.component()
                );
                assert!(
                    component
                        .representations()
                        .contains(&ResidentRepresentation::DeviceCopiedBinding),
                    "{} component {} must declare device-copy representation alternative",
                    descriptor.identity.model_architecture,
                    component.component()
                );
            }
        }
    }

    #[test]
    fn auxiliary_resident_footprints_are_complete() {
        use crate::arch::runtime_footprint::AUXILIARY_RESIDENT_FOOTPRINTS;
        assert!(
            !AUXILIARY_RESIDENT_FOOTPRINTS.is_empty(),
            "non-ASR auxiliary owners must have resident footprint rows"
        );
        let mut names = BTreeSet::new();
        for (name, facet) in AUXILIARY_RESIDENT_FOOTPRINTS {
            assert!(
                names.insert(*name),
                "duplicate auxiliary resident footprint: {name}"
            );
            facet.validate().unwrap_or_else(|error| {
                panic!("auxiliary resident footprint {name} is invalid: {error:?}")
            });
            assert!(
                facet.component_count() > 0,
                "auxiliary resident footprint {name} is empty"
            );
        }
        for required in [
            "firered-stream-vad",
            "redimnet2",
            "pyannote-segmentation",
            "diarizen-segmentation",
            "nemotron-diarization",
            "firered-punc",
            "qwen3-forced-aligner",
        ] {
            assert!(
                names.contains(required),
                "auxiliary resident footprint missing {required}"
            );
        }
    }

    fn firered_llm_split_request_runtimes_enter_system_memory_owner() {
        let root = models_dir();
        let shared = ProductionSyntax::collect(&root.join("model_executor.rs"));
        let fire_red = ProductionSyntax::collect(&root.join("firered_llm/executor.rs"));
        assert!(shared.calls_or_invokes_method("allocate_session"));
        assert!(fire_red.references_identifier("ModelExecutor"));
        assert!(fire_red.calls_or_invokes_method("system_memory_quote"));
        assert!(
            fire_red.calls_or_invokes_method("allocate_session"),
            "the adapter constructed after encoder teardown still requires admission"
        );
    }

    fn resident_construction_publication_inventory_is_complete() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut surfaces = BTreeSet::new();
        for (surface, relative, symbol, _status) in RESIDENT_CONSTRUCTION_PUBLICATION_INVENTORY {
            let path = root.join(relative);
            assert!(
                path.is_file(),
                "resident inventory path is missing: {relative}"
            );
            surfaces.insert(*surface);
            let syntax = ProductionSyntax::collect(&path);
            assert!(
                syntax.references_identifier(symbol) || syntax.calls_or_invokes_method(symbol),
                "resident inventory path {relative} does not expose canonical symbol {symbol}"
            );
        }
        assert!(surfaces.contains(&ResidentSurface::Models));
        assert!(surfaces.contains(&ResidentSurface::GgmlRuntime));
        assert!(surfaces.contains(&ResidentSurface::Auxiliary));
    }

    fn lease_construction_sites_match_inventory_both_directions() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs_files(&root, &mut files);
        let mut discovered = BTreeSet::new();
        for file in files {
            let relative = source_relative(&root, &file);
            if relative == "models/family_source_gates.rs" {
                continue;
            }
            let syntax = ProductionSyntax::collect(&file);
            for method in LEASE_CONSTRUCTION_METHODS {
                if syntax.calls_or_invokes_method(method) {
                    discovered.insert((relative.clone(), (*method).to_string()));
                }
            }
        }
        let inventory: BTreeSet<(String, String)> = LEASE_CONSTRUCTION_INVENTORY
            .iter()
            .map(|(path, method)| ((*path).to_string(), (*method).to_string()))
            .collect();
        let unlisted: Vec<_> = discovered.difference(&inventory).cloned().collect();
        let stale: Vec<_> = inventory.difference(&discovered).cloned().collect();
        assert!(
            unlisted.is_empty(),
            "lease construction sites are not inventoried: {unlisted:?}"
        );
        assert!(
            stale.is_empty(),
            "lease construction inventory has stale sites: {stale:?}"
        );
    }

    fn k5_machine_discovery_matches_resident_construction_inventory_both_directions() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let discovered = discover_resident_construction_inventory(&root);
        let inventory = resident_inventory_set();
        let unlisted: Vec<_> = discovered.difference(&inventory).cloned().collect();
        let stale: Vec<_> = inventory.difference(&discovered).cloned().collect();
        assert!(
            unlisted.is_empty(),
            "K5 resident construction discovery found unlisted surfaces: {unlisted:?}"
        );
        assert!(
            stale.is_empty(),
            "K5 resident construction inventory has stale surfaces: {stale:?}"
        );

        let fixture_root = tempfile::tempdir().expect("K5 fixture root");
        std::fs::write(
            fixture_root.path().join("fixture.rs"),
            "struct FooResidentCache;\n",
        )
        .expect("write K5 resident fixture");
        let fixture = (
            "fixture.rs".to_string(),
            "FooResidentCache".to_string(),
            "resident-cache".to_string(),
        );
        let fixture_discovered = discover_resident_construction_inventory(fixture_root.path());
        assert!(
            fixture_discovered.contains(&fixture),
            "K5 fixture must be discovered from real Rust syntax"
        );
        assert!(
            fixture_discovered
                .difference(&inventory)
                .any(|row| row == &fixture),
            "K5 fixture must fail the unlisted-side difference"
        );
    }

    fn thread_affine_backend_cache_is_scoped_and_receipted() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/ggml_runtime/cpu_graph/backend.rs");
        let source = std::fs::read_to_string(path).expect("read cpu graph source");
        assert!(source.contains("struct CachedBackendKey"));
        assert!(source.contains("current_native_execution_scope_id"));
        let admission = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src/ggml_runtime/backend_memory_admission.rs");
        assert!(
            ProductionSyntax::collect(&admission)
                .calls_or_invokes_method("current_native_execution_scope_id")
        );
        assert!(
            !source.contains(
                "scope_id: crate::models::native_execution_services::NativeExecutionScopeId"
            ),
            "GPU backend contexts are thread+device state; request scopes must not split them"
        );
        assert!(source.contains(
            "_receipt_owner: Option<crate::models::runtime_receipts::RuntimeOwnerGuard>"
        ));
        assert!(source.contains("impl Drop for GgmlBackendLifetime"));
        assert!(source.contains("ggml_backend_free_status(self.raw.as_ptr())"));
    }

    fn production_loaded_weight_publication_does_not_use_tls_owner_table() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/ggml_runtime/cpu_graph");
        let mut files = vec![root.with_extension("rs")];
        collect_rs_files(&root, &mut files);
        for path in files {
            let syntax = ProductionSyntax::collect(&path);
            assert!(
                !syntax.references_identifier("LOADED_WEIGHT_CONTEXT_BY_KEY"),
                "production loaded-weight publication must not use LOADED_WEIGHT_CONTEXT_BY_KEY in {}",
                path.display()
            );
        }
        let syntax = ProductionSyntax::collect(&root.join("weights.rs"));
        assert!(
            syntax.references_identifier("LoadedWeightOwnerCache"),
            "production loaded-weight publication must enter the NES-owned owner cache"
        );
        assert!(
            syntax.calls_or_invokes_method("current_loaded_weight_owners"),
            "production load_gguf_weight_context must receive the installed NES owner cache"
        );
    }

    /// K2 completeness lock: the inventory-derived family set must equal the
    /// on-disk set of dedicated ggml-executor families. A new executor file with no
    /// descriptor row (or a removed family with a stale descriptor) fails here.
    fn k2_every_ggml_executor_family_is_registered() {
        let models_dir = models_dir();
        let on_disk = on_disk_ggml_executor_families(&models_dir);
        let registered = registered_ggml_executor_families();

        let unregistered: Vec<_> = on_disk.difference(&registered).cloned().collect();
        let stale: Vec<_> = registered.difference(&on_disk).cloned().collect();

        assert!(
            unregistered.is_empty(),
            "K2 resident-runtime gate: these families have a dedicated ggml executor but \
         no canonical architecture descriptor/module_slug: {unregistered:?}"
        );
        assert!(
            stale.is_empty(),
            "K2 resident-runtime gate: these registered module_slugs have no dedicated \
         ggml executor on disk: {stale:?}"
        );
    }

    /// K2 checks production code in every registered family. Throughput and
    /// peak memory still need a mixed-duration run on the target backend.
    fn k2_registered_families_reference_a_resident_cache() {
        let models_dir = models_dir();
        let shared = ProductionSyntax::collect(&models_dir.join("model_executor.rs"));
        assert!(shared.references_identifier(OFFLINE_SESSION_POOL));
        assert!(shared.calls_or_invokes_method("checkout_session_scoped"));
        for family in registered_ggml_executor_families() {
            let family_dir = models_dir.join(&family);
            let mut rs_files = Vec::new();
            collect_rs_files(&family_dir, &mut rs_files);
            let mut actor = false;
            let mut uses_shared_owner = false;
            let mut capacity_key = false;
            let mut common_shape = false;
            for file in rs_files {
                let production = ProductionSyntax::collect(&file);
                actor |= production.references_identifier(OFFLINE_SESSION_POOL);
                uses_shared_owner |= production.references_identifier("ModelExecutor");
                capacity_key |= production.references_identifier("Seq2SeqResidentCapacity");
                common_shape |= production.references_identifier("CapacityKeyed")
                    || production.references_identifier("SharedDecoder");
            }
            assert!(
                actor ^ uses_shared_owner,
                "K2 resident-runtime gate: family '{family}' must use exactly one of its own \
             exclusive session pool and the shared model executor for offline weight reuse"
            );
            assert!(
                !capacity_key || common_shape,
                "K2 resident-runtime gate: family '{family}' must share an offline envelope \
             when its actor key contains the decoder capacity"
            );
        }
    }

    /// K3: a resident native owner is valid only on the exact execution lane that
    /// built it. The source token check complements the Rust key type itself:
    /// the cache owner, whether shared or family-local, derives its key through
    /// the central lane resolver.
    fn k3_registered_families_reference_physical_execution_lane_identity() {
        let models_dir = models_dir();
        let shared = ProductionSyntax::collect(&models_dir.join("model_executor.rs"));
        assert!(shared.references_identifier("ExecutionLaneKey"));
        assert!(shared.calls_or_invokes_method("current_execution_lane_key"));
        for family in registered_ggml_executor_families() {
            let family_dir = models_dir.join(&family);
            let mut rs_files = Vec::new();
            collect_rs_files(&family_dir, &mut rs_files);
            let mut references_lane_key = false;
            let mut derives_lane_key = false;
            let mut uses_shared_owner = false;
            for file in rs_files {
                let syntax = ProductionSyntax::collect(&file);
                // The auxiliary forced aligner is not a Qwen ASR executor. It
                // has a distinct resident owner whose per-stage lanes still
                // have to go through the same central resolver.
                if file == models_dir.join("qwen/forced_aligner_runtime.rs") {
                    assert!(!syntax.references_identifier("ModelExecutor"));
                    assert!(syntax.references_identifier("ExecutionLaneKey"));
                    assert!(syntax.calls_or_invokes_method("current_execution_lane_key"));
                    continue;
                }
                uses_shared_owner |= syntax.references_identifier("ModelExecutor");
                references_lane_key |= syntax.references_identifier("ExecutionLaneKey");
                derives_lane_key |= syntax.calls_or_invokes_method("current_execution_lane_key")
                    || syntax.calls_or_invokes_method("native_execution_lane");
            }
            if uses_shared_owner {
                assert!(
                    !references_lane_key && !derives_lane_key,
                    "K3 execution-lane gate: family '{family}' must leave lane keys to its shared owner"
                );
                continue;
            }
            assert!(
                references_lane_key && derives_lane_key,
                "K3 execution-lane gate: resident family '{family}' does not derive its \
             backend-owner cache identity through ExecutionLaneKey and the explicit request lane \
             (or the shared current_execution_lane_key adapter). \
             A coarse GgmlCpuGraphBackend key aliases providers and physical cards."
            );
        }
    }

    fn k4_family_modules_do_not_bypass_owner_bound_runtime_primitives() {
        let forbidden_symbols = [
            "checkout_thread_affine_admitted_object",
            "ThreadAffineAdmittedObjectCache",
            "take_generation_tagged",
            "with_thread_local_cached_mut_by_key",
            "UnloadGenerationGated",
            "BoundedRuntimeCache",
            "DOLPHIN_WEIGHTS_POOL",
        ];
        let mut violations = Vec::new();
        for (relative, file) in model_and_shared_sources() {
            if matches!(
                relative.as_str(),
                "family_source_gates.rs" | "admitted_thread_affine_object_cache.rs"
            ) {
                continue;
            }
            let syntax = ProductionSyntax::collect(&file);
            for symbol in forbidden_symbols {
                if syntax.references_identifier(symbol) || syntax.calls_or_invokes_method(symbol) {
                    violations.push(format!("{relative}: {symbol}"));
                }
            }
            for trait_name in ["Send", "Sync"] {
                if syntax.has_unsafe_impl_for(trait_name) {
                    violations.push(format!("{relative}: unsafe impl {trait_name}"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "K4 owner-bound lifetime gate: family code bypasses admitted owner/pinned actor primitives: {violations:?}"
        );
    }

    fn k4_persistent_auxiliary_families_reference_their_declared_owner_shape() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        for (relative, required) in [
            ("diarize/embed/policy_family.rs", "AuxiliaryRuntimeCacheKey"),
            (
                "diarize/nemotron/policy.rs",
                "AuxiliaryPinnedRuntimeCacheKey",
            ),
            (
                "diarize/segment/policy_runtime.rs",
                "AuxiliaryRuntimeCacheKey",
            ),
            ("models/firered_punc/policy_runtime.rs", "SessionWorker"),
            ("models/qwen/forced_aligner_runtime.rs", "SystemMemoryOwner"),
        ] {
            let syntax = ProductionSyntax::collect(&root.join(relative));
            assert!(
                syntax.references_identifier(required),
                "K4 auxiliary ownership gate: {relative} does not reference declared owner primitive {required}"
            );
        }
    }

    const CANDIDATE_PROTOCOL_SYMBOLS: &[&str] = &[
        "ExecutionCacheJournalScope",
        "CandidateAdmission",
        "attest_and_commit",
    ];

    const CANDIDATE_PROTOCOL_PRODUCTION_SITES: &[&str] = &[
        "models/default_model_activation.rs",
        "models/native_execution_services.rs",
    ];

    fn discover_candidate_protocol_sites(src_root: &Path) -> BTreeSet<(String, String)> {
        let mut files = Vec::new();
        collect_rs_files(src_root, &mut files);
        let mut discovered = BTreeSet::new();
        for file in files {
            let relative = source_relative(src_root, &file);
            if relative == "models/family_source_gates.rs" {
                continue;
            }
            let syntax = ProductionSyntax::collect(&file);
            for symbol in CANDIDATE_PROTOCOL_SYMBOLS {
                if syntax.references_identifier(symbol) {
                    discovered.insert((relative.clone(), (*symbol).to_string()));
                }
            }
        }
        discovered
    }

    fn candidate_protocol_production_sites_match_inventory_both_directions() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let discovered = discover_candidate_protocol_sites(&root);
        let mut inventory = BTreeSet::new();
        for path in CANDIDATE_PROTOCOL_PRODUCTION_SITES {
            let syntax = ProductionSyntax::collect(&root.join(path));
            for symbol in CANDIDATE_PROTOCOL_SYMBOLS {
                if syntax.references_identifier(symbol) {
                    inventory.insert(((*path).to_string(), (*symbol).to_string()));
                }
            }
        }
        let unlisted: Vec<_> = discovered.difference(&inventory).cloned().collect();
        let stale: Vec<_> = inventory.difference(&discovered).cloned().collect();
        assert!(
            unlisted.is_empty(),
            "handwritten candidate retry/publication protocol used outside run_execution_candidate_attempt / set-default transaction sites: {unlisted:?}"
        );
        assert!(
            stale.is_empty(),
            "candidate protocol inventory has stale sites: {stale:?}"
        );
        let nes = ProductionSyntax::collect(&root.join("models/native_execution_services.rs"));
        assert!(
            nes.references_identifier("CandidateAdmission")
                && nes.references_identifier("ExecutionCacheJournalScope"),
            "candidate attempts must own an admission and publication journal"
        );
    }

    #[test]
    fn handwritten_candidate_retry_publication_bypass_fails_source_audit() {
        let fixture_root = tempfile::tempdir().expect("candidate bypass fixture root");
        std::fs::write(
            fixture_root.path().join("family_local_retry.rs"),
            r#"
            fn family_local_retry(plan: ExecutionPlan) {
                for candidate in plan.candidates() {
                    let _scope = ExecutionCacheJournalScope::begin();
                    let _ = CandidateAdmission { journal, reservation };
                }
            }
        "#,
        )
        .expect("write handwritten bypass fixture");
        let discovered = discover_candidate_protocol_sites(fixture_root.path());
        assert!(
            discovered.iter().any(|(path, symbol)| {
                path == "family_local_retry.rs"
                    && (symbol == "ExecutionCacheJournalScope" || symbol == "CandidateAdmission")
            }),
            "source audit must fail closed on a new handwritten candidate retry/publication loop, got {discovered:?}"
        );
    }

    fn candidate_retry_publication_without_attempt_is_forbidden() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs_files(&root, &mut files);
        let mut discovered = Vec::new();
        for file in files {
            let relative = source_relative(&root, &file);
            if relative == "models/family_source_gates.rs"
                || relative == "models/default_model_activation.rs"
                || relative == "models/native_execution_services.rs"
            {
                continue;
            }
            let syntax = ProductionSyntax::collect(&file);
            let inspects_plan = syntax.calls_or_invokes_method("candidates");
            let publishes = syntax.references_identifier("ExecutionCacheJournalScope")
                || syntax.calls_or_invokes_method("stage_execution_cache_commit")
                || syntax.references_identifier("CandidateAdmission")
                || syntax.calls_or_invokes_method("attest_and_commit");
            if inspects_plan
                && publishes
                && !syntax.calls_or_invokes_method("run_execution_candidate_attempt")
            {
                discovered.push(relative);
            }
        }
        assert!(
            discovered.is_empty(),
            "handwritten candidate retry/publication loop bypasses run_execution_candidate_attempt: {discovered:?}"
        );

        let fixture_root = tempfile::tempdir().expect("retry publication fixture root");
        std::fs::write(
            fixture_root.path().join("bypass.rs"),
            r#"
            fn handwritten(plan: ExecutionPlan) {
                for candidate in plan.candidates() {
                    stage_execution_cache_commit(|| {});
                }
            }
        "#,
        )
        .expect("write retry publication fixture");
        let fixture = ProductionSyntax::collect(&fixture_root.path().join("bypass.rs"));
        assert!(
            fixture.calls_or_invokes_method("candidates")
                && fixture.calls_or_invokes_method("stage_execution_cache_commit")
                && !fixture.calls_or_invokes_method("run_execution_candidate_attempt"),
            "source audit must fail closed on a new handwritten candidate retry/publication loop"
        );
    }

    fn family_modules_do_not_own_candidate_retry_loops() {
        let models = models_dir();
        for family in on_disk_ggml_executor_families(&models) {
            let family_dir = models.join(&family);
            let mut rs_files = Vec::new();
            collect_rs_files(&family_dir, &mut rs_files);
            for file in rs_files {
                let syntax = ProductionSyntax::collect(&file);
                assert!(
                    !syntax.calls_or_invokes_method("candidates"),
                    "family {} must not hand-write a candidate retry/publication loop; production retries belong in run_execution_candidate_attempt callers ({})",
                    family,
                    file.display()
                );
                for symbol in CANDIDATE_PROTOCOL_SYMBOLS {
                    assert!(
                        !syntax.references_identifier(symbol),
                        "family {family} must not construct CandidateAdmission / cache journals directly ({symbol})"
                    );
                }
            }
        }
    }

    fn production_activation_reserve_does_not_use_placeholder_bytes() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src/models/native_execution_services.rs");
        let source = std::fs::read_to_string(&path).expect("read NES source");
        let quote = source
            .split("fn quote_and_reserve_current_candidate_activation")
            .nth(1)
            .expect("quote_and_reserve_current_candidate_activation")
            .split("pub(crate) fn run_execution_candidate_attempt")
            .next()
            .expect("quote function body");
        let production = source
            .split("pub(crate) fn quote_and_reserve_candidate_activation")
            .next()
            .expect("production quote helpers precede the candidate activation function");
        assert!(
            !quote.contains("4096") && !quote.contains("HOST_IMPORT_GATE"),
            "activation quote must not use a placeholder page: {quote}"
        );
        assert!(
            !quote.contains("peak_bytes: 0,"),
            "activation quote must not reserve unknown domains as zero: {quote}"
        );
        let plan = production
            .split("fn quote_activation_group")
            .nth(1)
            .expect("quote_activation_group")
            .split("pub(crate) fn quote_and_reserve_candidate_activation")
            .next()
            .expect("plan body");
        assert!(
            plan.contains("NativeMemoryAdmissionPlan") && plan.contains("NativeQuotedBackendGroup"),
            "activation quote must go through NativeMemoryAdmissionPlan / ggml: {plan}"
        );
        assert!(
            !plan.contains("peak_bytes: 0,"),
            "activation plan must not emit zero-byte domain rows: {plan}"
        );
        assert!(
            !production.contains("candidate-activation-device-copy")
                && !production.contains("quote_discrete_activation_group")
                && !production.contains("candidate-activation-host-copy")
                && !production.contains("resource_id.contains"),
            "activation must not forecast mmap bytes as a discrete GPU buffer: {production}"
        );
        assert!(
            production.contains("reserve_pack_mapping")
                && production.contains("open_mapping_envelope")
                && !production.contains("observed_peak_bytes == Some(0)"),
            "pack activation must open the mapping envelope directly: {production}"
        );
        let pack_plan = source
            .split("fn quote_pack_activation_plan")
            .nth(1)
            .expect("quote_pack_activation_plan")
            .split("fn admission_plan_from_quoted_groups")
            .next()
            .expect("pack plan body");
        assert!(
            pack_plan.contains("HOST_IMPORT")
                && pack_plan.contains("candidate-activation-host-import")
                && pack_plan.contains("PackMappingQuote")
                && pack_plan.contains("requested_bytes")
                && !pack_plan.contains("GGML_BACKEND_MEMORY_REQUEST_BUFFER")
                && !pack_plan.contains("already_open_file_backed")
                && !pack_plan.contains("or_else"),
            "activation must quote only the already-open pack mapping as host-import: {pack_plan}"
        );
        assert!(
            plan.contains("HOST_IMPORT") && plan.contains("candidate-activation-host-import"),
            "activation must quote the already-open pack mapping as host-import: {plan}"
        );
        assert!(
            !quote.contains("verified_pack_from_preflight_for_test")
                && !quote.contains("leaked_tiny_runtime_source_preflight")
                && !quote.contains("#[cfg(test)]"),
            "production quote must not depend on a test-only fake pack: {quote}"
        );
        assert!(
            quote.contains("CandidateActivationQuoteSource::Pack")
                && quote.contains("CandidateActivationQuoteSource::Declared")
                && quote.contains("quote_and_reserve_declared_host_resident"),
            "current activation quote must select pack vs declared owner bytes: {quote}"
        );
        assert!(
            !quote.contains("declared_stream_vad_resident_quote")
                && !quote.contains("FireRedStreamVadModel::system_memory_quote"),
            "packless attempts must not default to the Stream-VAD blob: {quote}"
        );
    }

    fn forced_aligner_owner_cannot_reintroduce_unpriced_live_resources() {
        let source = std::fs::read_to_string(models_dir().join("qwen/forced_aligner_runtime.rs"))
            .expect("read owner source")
            .replace("\r\n", "\n");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production source prefix");
        assert!(
            !production.contains("unpriced_resource_descriptor")
                && !production.contains("NotPricedLegacy"),
            "forced aligner reintroduced an unpriced live resource"
        );
    }

    fn candidate_admission_precedes_execution_and_attestation_precedes_publication() {
        let source =
            std::fs::read_to_string(models_dir().join("native_execution_services.rs")).unwrap();
        let body = source
            .split_once("pub(crate) fn run_execution_candidate_attempt")
            .unwrap()
            .1
            .split_once("pub enum NativeExecutionServicesError")
            .unwrap()
            .0;
        let ordered = [
            "ExecutionCacheJournalScope::begin()",
            "quote_and_reserve_current_candidate_activation(",
            "admission.reservation = Some(reservation)",
            "let result = operation()",
            "failure_sink.failure()",
            "observed_placement_violation(",
            "admission.reservation.is_some()",
            "admission.journal.finish(committed)",
            "drop(admission.reservation)",
        ];
        let mut remaining = body;
        for step in ordered {
            remaining = remaining
                .split_once(step)
                .unwrap_or_else(|| {
                    panic!("missing or out-of-order candidate admission step: {step}")
                })
                .1;
        }
    }

    pub(super) fn check_source_ownership() {
        k1_host_f32_loader_sites_match_inventory();
        firered_llm_split_request_runtimes_enter_system_memory_owner();
        resident_construction_publication_inventory_is_complete();
        lease_construction_sites_match_inventory_both_directions();
        k5_machine_discovery_matches_resident_construction_inventory_both_directions();
        thread_affine_backend_cache_is_scoped_and_receipted();
        production_loaded_weight_publication_does_not_use_tls_owner_table();
        k2_every_ggml_executor_family_is_registered();
        k2_registered_families_reference_a_resident_cache();
        k3_registered_families_reference_physical_execution_lane_identity();
        k4_family_modules_do_not_bypass_owner_bound_runtime_primitives();
        k4_persistent_auxiliary_families_reference_their_declared_owner_shape();
        candidate_protocol_production_sites_match_inventory_both_directions();
        candidate_retry_publication_without_attempt_is_forbidden();
        family_modules_do_not_own_candidate_retry_loops();
        production_activation_reserve_does_not_use_placeholder_bytes();
        forced_aligner_owner_cannot_reintroduce_unpriced_live_resources();
        candidate_admission_precedes_execution_and_attestation_precedes_publication();
    }
}

mod source_preflight_audit {
    //! Source-level architecture gate for the GGUF runtime provenance boundary.
    //!
    //! Rust's type system enforces preflight once a constructor accepts the typed
    //! value. This audit closes the remaining escape hatches: a new family must
    //! not call an unpreflighted tensor-reader or bare-source native weight loader
    //! from production runtime code. Import/conversion boundaries and test-only
    //! modules deliberately remain able to inspect arbitrary GGUF sources.

    use super::{is_test_only, parse_source, rust_files_below};
    use std::path::{Path, PathBuf};

    use syn::visit::{self, Visit};
    use syn::{
        Expr, ExprMethodCall, ExprPath, ExprStruct, ImplItemFn, ItemFn, ItemImpl, ItemMod, Member,
    };

    const UNPREFLIGHTED_READER_METHODS: &[&str] =
        &["from_path", "from_runtime_source", "from_preflight_parts"];
    const DIRECT_METADATA_FUNCTIONS: &[&str] = &[
        "read_gguf_metadata",
        "read_gguf_metadata_from_runtime_source",
        "read_gguf_metadata_from_context",
        "read_gguf_tensor_index",
        "read_gguf_tensor_index_from_runtime_source",
        "read_gguf_tensor_index_from_context",
        "load_gguf_metadata_and_tensor_index_with_c_parser_sandbox",
    ];

    #[derive(Debug)]
    struct Violation {
        path: PathBuf,
        operation: String,
    }

    struct ProductionRuntimeVisitor<'a> {
        path: &'a Path,
        family_source: bool,
        models_source: bool,
        source_import_function: bool,
        violations: Vec<Violation>,
    }

    impl ProductionRuntimeVisitor<'_> {
        fn reject(&mut self, operation: impl Into<String>) {
            self.violations.push(Violation {
                path: self.path.to_path_buf(),
                operation: operation.into(),
            });
        }
    }

    impl<'ast> Visit<'ast> for ProductionRuntimeVisitor<'_> {
        fn visit_item_mod(&mut self, node: &'ast ItemMod) {
            if !is_test_only(&node.attrs) {
                visit::visit_item_mod(self, node);
            }
        }

        fn visit_item_fn(&mut self, node: &'ast ItemFn) {
            if !is_test_only(&node.attrs) {
                let previous = self.source_import_function;
                let name = node.sig.ident.to_string();
                self.source_import_function = (self.path.ends_with("models/whisper/tokenizer.rs")
                        && matches!(name.as_str(), "load_whisper_hf_tokenizer_import_v0" | "read_json_file"))
                    // These inspect a pack without executing it: quantization audit and
                    // the pull pre-replacement identity snapshot, respectively.
                    || (self.path.ends_with("models/pack_quant_audit.rs") && name == "audit_local_pack_quant_floor")
                    || (self.path.ends_with("models/runtime_cache_coordinator.rs") && name == "pack_content_id_for_path_before_replace")
                    || (self.path.ends_with("models/native_execution_services/session.rs") && name == "process_thread_limit");
                visit::visit_item_fn(self, node);
                self.source_import_function = previous;
            }
        }

        fn visit_item_impl(&mut self, node: &'ast ItemImpl) {
            if !is_test_only(&node.attrs) {
                visit::visit_item_impl(self, node);
            }
        }

        fn visit_item_use(&mut self, node: &'ast syn::ItemUse) {
            fn raw_writer(tree: &syn::UseTree) -> bool {
                match tree {
                    syn::UseTree::Path(path) => raw_writer(&path.tree),
                    syn::UseTree::Name(name) => name.ident == "write_gguf_file_v0",
                    syn::UseTree::Rename(name) => name.ident == "write_gguf_file_v0",
                    syn::UseTree::Group(group) => group.items.iter().any(raw_writer),
                    syn::UseTree::Glob(_) => false,
                }
            }
            fn raw_fs_import(tree: &syn::UseTree, in_std: bool, in_fs: bool, models: bool) -> bool {
                match tree {
                    syn::UseTree::Path(path) => {
                        let is_std = in_std || path.ident == "std";
                        let is_fs = in_fs || (in_std && path.ident == "fs");
                        raw_fs_import(&path.tree, is_std, is_fs, models)
                    }
                    syn::UseTree::Name(name) => {
                        in_fs
                            && models
                            && matches!(name.ident.to_string().as_str(), "read" | "read_to_string")
                    }
                    syn::UseTree::Rename(name) => {
                        (in_std && name.ident == "fs")
                            || (in_fs
                                && (matches!(
                                    name.ident.to_string().as_str(),
                                    "File" | "OpenOptions" | "self"
                                ) || (models
                                    && matches!(
                                        name.ident.to_string().as_str(),
                                        "read" | "read_to_string"
                                    ))))
                    }
                    syn::UseTree::Group(group) => group
                        .items
                        .iter()
                        .any(|item| raw_fs_import(item, in_std, in_fs, models)),
                    syn::UseTree::Glob(_) => in_fs,
                }
            }
            if !is_test_only(&node.attrs) {
                if raw_writer(&node.tree) && !self.path.ends_with("models/oasr_metadata.rs") {
                    self.reject("direct raw GGUF writer import");
                }
                if raw_fs_import(&node.tree, false, false, self.models_source) {
                    self.reject("raw filesystem import can bypass preflight file access");
                }
            }
            visit::visit_item_use(self, node);
        }

        fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
            if !is_test_only(&node.attrs) {
                visit::visit_impl_item_fn(self, node);
            }
        }

        fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
            fn is_open_options(expr: &Expr) -> bool {
                match expr {
                    Expr::MethodCall(call) => is_open_options(&call.receiver),
                    Expr::Call(call) => {
                        matches!(call.func.as_ref(), Expr::Path(path) if path.path.segments.iter().any(|part| part.ident == "OpenOptions"))
                    }
                    Expr::Reference(reference) => is_open_options(&reference.expr),
                    Expr::Paren(paren) => is_open_options(&paren.expr),
                    _ => false,
                }
            }
            if self.family_source
                && !self.source_import_function
                && node.method == "open"
                && is_open_options(&node.receiver)
            {
                self.reject("direct family file access OpenOptions::open");
            }
            if node.method == "load_gguf_weight_context" {
                self.reject("bare-source load_gguf_weight_context");
            }
            if node.method == "ok"
                && let Expr::Call(call) = node.receiver.as_ref()
                && let Expr::Path(function) = call.func.as_ref()
                && function.path.segments.last().is_some_and(|segment| {
                    segment.ident == "load_gguf_weight_context_from_preflight"
                })
            {
                self.reject("suppressed load_gguf_weight_context_from_preflight error");
            }
            visit::visit_expr_method_call(self, node);
        }

        fn visit_expr_path(&mut self, node: &'ast ExprPath) {
            let segments: Vec<_> = node
                .path
                .segments
                .iter()
                .map(|segment| segment.ident.to_string())
                .collect();
            if !self.source_import_function && segments.len() >= 2 {
                let parent = segments[segments.len() - 2].as_str();
                let name = segments[segments.len() - 1].as_str();
                if (parent == "File" && name == "open")
                    || (self.models_source
                        && parent == "fs"
                        && matches!(name, "read" | "read_to_string"))
                {
                    self.reject(format!("direct family file access {parent}::{name}"));
                }
            }
            if segments
                .last()
                .is_some_and(|name| name == "write_gguf_file_v0")
                && !self.path.ends_with("models/oasr_metadata.rs")
            {
                self.reject("direct raw GGUF writer");
            }
            if segments.len() >= 2
                && segments[segments.len() - 2] == "GgufTensorDataReader"
                && UNPREFLIGHTED_READER_METHODS
                    .iter()
                    .any(|method| segments.last().is_some_and(|last| last == method))
            {
                self.reject(format!(
                    "unpreflighted tensor reader {}",
                    segments.last().expect("non-empty path")
                ));
            }
            if let Some(last) = segments.last()
                && DIRECT_METADATA_FUNCTIONS
                    .iter()
                    .any(|function| last == function)
            {
                self.reject(format!("direct GGUF header read {last}"));
            }
            visit::visit_expr_path(self, node);
        }

        fn visit_expr_struct(&mut self, node: &'ast ExprStruct) {
            for field in &node.fields {
                let Member::Named(member) = &field.member else {
                    continue;
                };
                if member == "runtime_source_preflight"
                    && matches!(
                        &field.expr,
                        syn::Expr::Path(path)
                            if path.path.segments.last().is_some_and(|segment| segment.ident == "None")
                    )
                {
                    self.reject("production request constructed without runtime preflight");
                }
            }
            visit::visit_expr_struct(self, node);
        }
    }

    fn is_model_package_import_boundary(path: &Path) -> bool {
        if path.file_name().and_then(|name| name.to_str()) != Some("package_import.rs") {
            return false;
        }
        let Some(parent) = path.parent() else {
            return false;
        };

        // Every model family owns its import/conversion seam in a package_import.rs
        // module. Match that shape instead of requiring a central family list.
        path.ancestors()
            .skip(1)
            .any(|ancestor| ancestor.ends_with(Path::new("src/models")) && ancestor != parent)
    }

    fn is_explicit_import_boundary(path: &Path) -> bool {
        const IMPORT_BOUNDARIES: &[&str] = &[
            // Non-standard import/conversion seams that are not named
            // `src/models/<family>/package_import.rs`.
            "src/models/diarize_pack_import.rs",
            "src/models/local_source_import.rs",
            "src/models/qwen/forced_aligner_import.rs",
            // Standalone public inspection ingress: it has no existing execution
            // preflight to reuse and returns only model identity.
            "src/api/backend/native_model_id.rs",
        ];
        is_model_package_import_boundary(path)
            || IMPORT_BOUNDARIES
                .iter()
                .any(|boundary| path.ends_with(boundary))
    }

    fn is_test_source(path: &Path) -> bool {
        path.components()
            .any(|component| component.as_os_str() == "tests")
            || path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .is_some_and(|stem| {
                    stem == "tests" || stem.ends_with("_tests") || stem.ends_with("_bench")
                })
    }

    fn audit_file(
        path: &Path,
        family_sources: &std::collections::BTreeSet<PathBuf>,
    ) -> Vec<Violation> {
        if is_explicit_import_boundary(path)
            || is_test_source(path)
            || path.ends_with("models/family_source_gates.rs")
        {
            return Vec::new();
        }
        let models_root = super::models_root();
        if let Ok(relative) = path.strip_prefix(&models_root)
            && let Some(first) = relative.components().next()
            && family_sources.contains(&models_root.join(first.as_os_str()).join("mod.rs"))
            && !family_sources.contains(path)
        {
            // An out-of-line test module is not production merely because its
            // file does not itself carry an inner cfg(test) attribute.
            return Vec::new();
        }
        let mut visitor = ProductionRuntimeVisitor {
            path,
            family_source: family_sources.contains(path),
            models_source: path.starts_with(models_root),
            source_import_function: false,
            violations: Vec::new(),
        };
        visitor.visit_file(&parse_source(path));
        visitor.violations
    }

    pub(super) fn production_runtime_construction_cannot_bypass_gguf_preflight() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let roots = [
            crate_root.join("src/models"),
            crate_root.join("src/diarize"),
            crate_root.join("src/api/backend"),
        ];
        let mut sources = Vec::new();
        for root in roots {
            rust_files_below(&root, &mut sources);
        }

        let family_sources = super::production_family_files(&super::models_root());
        let violations: Vec<_> = sources
            .iter()
            .flat_map(|path| audit_file(path, &family_sources))
            .collect();
        assert!(
            violations.is_empty(),
            "production GGUF runtime construction bypassed GgufRuntimeSourcePreflight:\n{}",
            violations
                .iter()
                .map(|violation| format!("- {}: {}", violation.path.display(), violation.operation))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn family_file_open_is_rejected_but_test_code_is_ignored() {
            let path = Path::new("src/models/example/runtime.rs");
            let mut visitor = ProductionRuntimeVisitor {
                path,
                family_source: true,
                models_source: true,
                source_import_function: false,
                violations: Vec::new(),
            };
            visitor.visit_file(&syn::parse_quote! {
                fn production() { let _ = std::fs::File::open("pack.oasr"); }
                #[cfg(test)] fn fixture() { let _ = std::fs::read("fixture"); }
            });
            assert_eq!(visitor.violations.len(), 1);
            assert_eq!(
                visitor.violations[0].operation,
                "direct family file access File::open"
            );
        }

        #[test]
        fn aliased_raw_filesystem_reads_are_rejected() {
            let path = Path::new("src/models/example/runtime.rs");
            for source in [
                "use std::fs::read as raw; fn load() { let _ = raw(\"model.oasr\"); }",
                "use std::fs::File as Raw; fn load() { let _ = Raw::open(\"model.oasr\"); }",
                "use std::fs as raw; fn load() { let _ = raw::read(\"model.oasr\"); }",
            ] {
                let mut visitor = ProductionRuntimeVisitor {
                    path,
                    family_source: true,
                    models_source: true,
                    source_import_function: false,
                    violations: Vec::new(),
                };
                visitor.visit_file(&syn::parse_file(source).expect("fixture syntax"));
                assert!(!visitor.violations.is_empty(), "must reject {source}");
            }
        }

        #[test]
        fn any_model_family_package_import_is_an_import_boundary() {
            assert!(is_model_package_import_boundary(Path::new(
                "crates/openasr-core/src/models/new_family/package_import.rs"
            )));
            assert!(is_model_package_import_boundary(Path::new(
                "src/models/new_family/variant/package_import.rs"
            )));
        }

        #[test]
        fn import_boundary_shape_is_fail_closed() {
            assert!(!is_model_package_import_boundary(Path::new(
                "crates/openasr-core/src/models/package_import.rs"
            )));
            assert!(!is_model_package_import_boundary(Path::new(
                "crates/openasr-core/src/models/new_family/import.rs"
            )));
            assert!(!is_model_package_import_boundary(Path::new(
                "crates/openasr-core/src/model_sources/new_family/package_import.rs"
            )));
        }

        #[test]
        fn non_standard_import_boundaries_remain_explicit_exceptions() {
            assert!(is_explicit_import_boundary(Path::new(
                "src/models/diarize_pack_import.rs"
            )));
            assert!(is_explicit_import_boundary(Path::new(
                "src/models/local_source_import.rs"
            )));
            assert!(is_explicit_import_boundary(Path::new(
                "src/models/qwen/forced_aligner_import.rs"
            )));
            assert!(is_explicit_import_boundary(Path::new(
                "src/api/backend/native_model_id.rs"
            )));
        }
    }
}
