-- Flatten structures the plain Markdown target would otherwise drop.
-- Figures: keep images (and sub-figures) and emit the caption as a paragraph.
-- Divs (LaTeX environments like ack, theorem, or HTML wrappers): keep contents.

local function caption_para(cap)
  if not cap or not cap.long or #cap.long == 0 then return nil end
  local inl = pandoc.utils.blocks_to_inlines(cap.long)
  local out = pandoc.Inlines({pandoc.Strong({pandoc.Str("Figure:")}), pandoc.Space()})
  out:extend(inl)
  return pandoc.Para(out)
end

function Figure(fig)
  local blocks = pandoc.Blocks({})
  blocks:extend(fig.content)
  local p = caption_para(fig.caption)
  if p then blocks:insert(p) end
  return blocks
end

local DIV_TITLES = { ack = "Acknowledgments", acks = "Acknowledgments", acknowledgments = "Acknowledgments" }

function Div(div)
  for _, cls in ipairs(div.classes) do
    if DIV_TITLES[cls] then
      local blocks = pandoc.Blocks({ pandoc.Header(1, DIV_TITLES[cls]) })
      blocks:extend(div.content)
      return blocks
    end
  end
  return div.content
end

-- Manual line breaks (\\) in titles would break a Markdown heading.
function Meta(meta)
  if meta.title then
    meta.title = pandoc.walk_inline(pandoc.Span(meta.title), {
      LineBreak = function() return pandoc.Space() end,
    }).content
  end
  return meta
end
